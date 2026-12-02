"""Compare the concept bottleneck (from results/run.json) with standard baselines on the same split.

Accuracy is on the full test set. Latency is per comment, from N_PROBE test comments
predicted one at a time with no cache, so it includes the network round trip.
"""

import asyncio
import json
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from common import DIRECT_Q, RESULTS, Clef, ClaudeJudge, cf_client, embed, embed_all, load_sample

N_PROBE = 50


def lr():
    return LogisticRegression(C=1.0, max_iter=2000)


def mlp():
    return MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, max_iter=2000, random_state=0)


def fit_eval(model, Xtr, ytr, Xte, yte):
    t0 = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    return model, float((model.predict(Xte) == yte).mean()), fit_s


def pct(xs):
    return float(np.median(xs) * 1000), float(np.percentile(xs, 95) * 1000)


async def main():
    train, test = load_sample()
    ytr, yte = train.label.values, test.label.values
    probe = test.head(N_PROBE)
    run = json.loads((RESULTS / "run.json").read_text())
    questions = [q["q"] for q in run["best"]["questions"]]
    rows = []

    def add(name, acc, fit_s, lat, cost_per_1k, note=""):
        p50, p95 = pct(lat) if lat else (None, None)
        rows.append({"method": name, "test_acc": acc, "fit_s": fit_s, "p50_ms": p50, "p95_ms": p95, "usd_per_1k": cost_per_1k, "note": note})
        print(f"{name}: acc {acc:.3f}", flush=True)

    # TF-IDF + LR: everything local.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    t0 = time.perf_counter()
    Xtr = vec.fit_transform(train.text)
    vec_s = time.perf_counter() - t0
    model, acc, fit_s = fit_eval(lr(), Xtr, ytr, vec.transform(test.text), yte)
    fit_s += vec_s
    lat = []
    for t in probe.text:
        t1 = time.perf_counter()
        model.predict(vec.transform([t]))
        lat.append(time.perf_counter() - t1)
    add("TF-IDF + LR", acc, fit_s, lat, 0.0)

    async with cf_client() as client:
        # BGE-M3 embeddings + LR / MLP.
        Etr, Ete = await embed_all(client, train), await embed_all(client, test)
        lat_embed = []
        for t in probe.text:
            _, dt = await embed(client, [t])
            lat_embed.append(dt)
        for name, m in (("BGE-M3 + LR", lr()), ("BGE-M3 + MLP", mlp())):
            _, acc, fit_s = fit_eval(m, Etr, ytr, Ete, yte)
            add(name, acc, fit_s, lat_embed, None, "embedding price not measured")

        for clef_name in ("clef-flash", "clef"):
            clef = Clef(client, clef_name)

            # One direct question, threshold tuned on train.
            ptr = (await clef.score(train, [DIRECT_Q]))[:, 0]
            pte = (await clef.score(test, [DIRECT_Q]))[:, 0]
            ths = np.linspace(0.05, 0.95, 91)
            th = ths[np.argmax([((ptr >= t) == ytr).mean() for t in ths])]
            lat, toks = [], []
            for t in probe.text:
                _, dt, n = await clef.ask(t, [DIRECT_Q])
                lat.append(dt)
                toks.append(n)
            add(f"{clef_name}, 1 direct question", float(((pte >= th) == yte).mean()), 0.0, lat, np.mean(toks) * clef.price / 1000, f"threshold {th:.2f}")

            # Question bottleneck + LR / MLP, using the best questions from the clef-flash search.
            Qtr, Qte = await clef.score(train, questions), await clef.score(test, questions)
            lat, toks = [], []
            for t in probe.text:
                _, dt, n = await clef.ask(t, questions)
                lat.append(dt)
                toks.append(n)
            cost = np.mean(toks) * clef.price / 1000
            note = f"question search took {run['loop_seconds']:.0f}s" if clef_name == "clef-flash" else "questions searched with clef-flash"
            for head, m in (("LR", lr()), ("MLP", mlp())):
                _, acc, fit_s = fit_eval(m, Qtr, ytr, Qte, yte)
                add(f"{clef_name} bottleneck ({len(questions)} q) + {head}", acc, fit_s, lat, cost, note)

    # Claude asked directly: probe sequentially for latency, then the rest concurrently.
    judge = ClaudeJudge()
    preds, lat = {}, []
    for row, t in zip(probe.row, probe.text):
        preds[row], dt = await judge.ask(t)
        lat.append(dt)
    rest = test[~test.row.isin(preds)]
    for row, (p, _) in zip(rest.row, await asyncio.gather(*(judge.ask(t) for t in rest.text))):
        preds[row] = p
    yhat = np.array([preds[r] for r in test.row])
    refusals = int((yhat == -1).sum())
    add("Claude Haiku 5.5, direct (low effort)", float((yhat == yte).mean()), 0.0, lat, judge.cost() / len(test) * 1000, f"{refusals} refusals counted wrong")

    (RESULTS / "compare.json").write_text(json.dumps(rows, indent=2))
    print("\n| Method | Test acc | Fit (s) | p50 latency (ms) | p95 (ms) | $ / 1k comments | Note |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        cost = "?" if r["usd_per_1k"] is None else f"{r['usd_per_1k']:.4f}"
        p50 = "-" if r["p50_ms"] is None else f"{r['p50_ms']:.1f}"
        p95 = "-" if r["p95_ms"] is None else f"{r['p95_ms']:.1f}"
        print(f"| {r['method']} | {r['test_acc']:.3f} | {r['fit_s']:.2f} | {p50} | {p95} | {cost} | {r['note']} |")


if __name__ == "__main__":
    asyncio.run(main())
