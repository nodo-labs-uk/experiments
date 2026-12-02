"""How many questions do we need, and how big should the embedding be?

Runs from the caches only (no API calls). For each dataset, with the smallest and the largest
training set:
- random: test accuracy of logistic regression on k randomly chosen questions, averaged over
  30 draws;
- greedy: k questions picked one at a time by 5-fold cross-validated accuracy on the training
  set only, then scored once on the test set;
- direct + greedy (smallest training set only): Clef-flash's answer to the task question, plus
  k questions picked greedily on top of it, the same way;
- PCA: the pretrained embedding (BGE-M3 and OpenAI for text, EmbeddingGemma-2 for images) cut to
  its first k principal components. PCA is fitted on the embeddings of the largest training pool
  (no labels), and logistic regression on the training set.
Results go to results/question_count.json.
"""

import asyncio
import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

import eurosat
import more
from common import DATA, DIRECT_Q, RESULTS, Clef, choice_probs
from curve import load_curve

KS = [1, 2, 4, 8, 16]
PCA_KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
DRAWS = 30


def lr():
    return LogisticRegression(C=1.0, max_iter=5000)


def acc(Xtr, ytr, Xte, yte) -> float:
    return float((lr().fit(Xtr, ytr).predict(Xte) == yte).mean())


def greedy_order(X, y, k_max, base=None) -> list[int]:
    """Columns of X in the order greedy forward selection adds them, on top of the fixed `base` columns."""
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    base = np.empty((len(X), 0)) if base is None else base
    chosen = []
    for _ in range(k_max):
        rest = [j for j in range(X.shape[1]) if j not in chosen]
        scores = [cross_val_score(lr(), np.hstack([base, X[:, chosen + [j]]]), y, cv=folds).mean() for j in rest]
        chosen.append(rest[int(np.argmax(scores))])
    return chosen


def stored(cache: str, df) -> np.ndarray | None:
    path = DATA / f"{cache}.npz"
    if not path.exists():
        return None
    d = np.load(path)
    return np.stack([d[str(r)] for r in df.row])


def datasets():
    """(name, trains, test, questions, clef cache prefix, embedding caches, direct answer function).

    The direct answer function returns Clef-flash's answer to the task question for a frame: one
    probability column for Civil Comments, one per class for the others.
    """
    trains, test = load_curve()
    qs = [q["q"] for q in json.loads((RESULTS / "run.json").read_text())["best"]["questions"]]
    yield "civil", trains, test, qs, "", {"BGE-M3": "bge_m3", "OpenAI": "civil_openai"}, lambda df: Clef(None).score(df, [DIRECT_Q])
    trains, test = eurosat.load()
    yield ("eurosat", trains, test, json.loads((RESULTS / "eurosat_questions.json").read_text()), "eurosat_", {"EmbeddingGemma-2": "eurosat_gemma"},
           lambda df: choice_probs(None, df, eurosat.QUESTION, eurosat.NAMES, "eurosat_choice"))
    for spec in more.SPECS:
        trains, test = spec.load()
        qs = json.loads((RESULTS / f"{spec.name}_questions.json").read_text())
        embs = {"BGE-M3": f"{spec.name}_bge_m3", "OpenAI": f"{spec.name}_openai"} if spec.kind == "text" else {"EmbeddingGemma-2": f"{spec.name}_gemma"}
        question = {"type": "choice", "instructions": spec.choice, "criteria": spec.classes}
        yield spec.name, trains, test, qs, f"{spec.name}_", embs, lambda df, q=question, s=spec: choice_probs(None, df, q, list(s.classes), f"{s.name}_choice")


async def main():
    rng = np.random.default_rng(0)
    out = {}
    for name, trains, test, questions, prefix, embs, direct in datasets():
        clef = Clef(None, dataset=prefix)
        yte = test.label.values
        Qte = await clef.score(test, questions)
        pool = trains[max(trains)]
        Dte = await direct(test)
        zero = (Dte[:, 0] >= 0.5).astype(int) if Dte.shape[1] == 1 else Dte.argmax(1)
        res = out[name] = {"n_questions": len(questions), "zero_shot": float((zero == yte).mean()), "sizes": {}}
        for n in (min(trains), max(trains)):
            train = trains[n]
            ytr = train.label.values
            Qtr = await clef.score(train, questions)
            ks = [k for k in KS if k < len(questions)] + [len(questions)]
            rand = {k: float(np.mean([acc(Qtr[:, c], ytr, Qte[:, c], yte) for c in (rng.choice(len(questions), k, replace=False) for _ in range(DRAWS))])) for k in ks}
            order = greedy_order(Qtr, ytr, max(KS))
            greedy = {k: acc(Qtr[:, order[:k]], ytr, Qte[:, order[:k]], yte) for k in ks if k <= max(KS)}
            r = res["sizes"][str(n)] = {"random": rand, "greedy": greedy, "greedy_first": [questions[j] for j in order[:4]], "pca": {}}
            if n == min(trains):
                Dtr = await direct(train)
                order_d = greedy_order(Qtr, ytr, max(KS), base=Dtr)
                both = lambda k, Q, D: np.hstack([D, Q[:, order_d[:k]]])
                r["direct_plus_greedy"] = {k: acc(both(k, Qtr, Dtr), ytr, both(k, Qte, Dte), yte) for k in [0] + [k for k in KS if k <= len(questions)]}
                r["direct_plus_all"] = acc(np.hstack([Dtr, Qtr]), ytr, np.hstack([Dte, Qte]), yte)
                print(f"{name:10s} zero-shot {res['zero_shot']:.3f}  direct + k questions {[(k, round(v * 100, 1)) for k, v in r['direct_plus_greedy'].items()]}  + all {r['direct_plus_all']:.3f}", flush=True)
            for label, cache in embs.items():
                Etr, Ete, Epool = stored(cache, train), stored(cache, test), stored(cache, pool)
                if Etr is None:
                    continue
                pca = PCA(min(max(PCA_KS), len(Epool)), random_state=0).fit(Epool)
                Ptr, Pte = pca.transform(Etr), pca.transform(Ete)
                curve = {k: acc(Ptr[:, :k], ytr, Pte[:, :k], yte) for k in PCA_KS if k <= Ptr.shape[1]}
                curve["full"] = acc(Etr, ytr, Ete, yte)
                r["pca"][label] = {"dims": Etr.shape[1], "acc": curve}
            print(f"{name:10s} n={n:5d}  greedy {[round(v * 100, 1) for v in greedy.values()]}  random {[round(rand[k] * 100, 1) for k in ks]}", flush=True)
            for label, p in r["pca"].items():
                print(f"{'':10s}         {label} PCA {[(k, round(v * 100, 1)) for k, v in p['acc'].items()]}", flush=True)
    (RESULTS / "question_count.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
