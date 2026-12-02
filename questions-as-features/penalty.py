"""How much the L2 penalty matters: logistic regression on the questions and on the full embeddings,
with no penalty, with fixed strengths, and with the strength chosen by 5-fold CV on the training set.

Uses only cached Clef answers and embeddings, so it makes no API calls. Writes results/penalty.json.
Pass a dataset name to run only that one; its results are merged into the file.

The full run is slow: the OpenAI embeddings (3,072 numbers) need thousands of solver iterations with
a weak penalty or none. results/penalty_partial.txt holds the output of a run that was stopped after
five datasets (civil, eurosat, amazon, banking, and goemotions at 120 labels); the post uses those.
"""

import asyncio
import json
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold

from common import RESULTS, Clef
from question_count import datasets, stored

CS = [0.01, 0.1, 1.0, 10.0, 100.0]


def fit_acc(model, Xtr, ytr, Xte, yte) -> float:
    return float((model.fit(Xtr, ytr).predict(Xte) == yte).mean())


def sweep(Xtr, ytr, Xte, yte) -> dict:
    out = {"none": fit_acc(LogisticRegression(penalty=None, max_iter=5000), Xtr, ytr, Xte, yte)}
    out |= {str(c): fit_acc(LogisticRegression(C=c, max_iter=5000), Xtr, ytr, Xte, yte) for c in CS}
    cv = LogisticRegressionCV(Cs=CS, cv=StratifiedKFold(5, shuffle=True, random_state=0), max_iter=5000)
    out["cv"] = fit_acc(cv, Xtr, ytr, Xte, yte)
    out["cv_C"] = float(np.atleast_1d(cv.C_)[0])
    return out


async def main(only: str | None):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    out = {}
    for name, trains, test, questions, prefix, embs, _ in datasets():
        if only and name != only:
            continue
        clef = Clef(None, dataset=prefix)
        yte = test.label.values
        Qte = await clef.score(test, questions)
        res = out[name] = {}
        for n in (min(trains), max(trains)):
            train = trains[n]
            ytr = train.label.values
            r = res[str(n)] = {"questions": sweep(await clef.score(train, questions), ytr, Qte, yte)}
            for label, cache in embs.items():
                Etr, Ete = stored(cache, train), stored(cache, test)
                if Etr is not None:
                    r[label] = sweep(Etr, ytr, Ete, yte)
            for label, s in r.items():
                print(f"{name:10s} n={n:5d} {label:16s} " + "  ".join(f"{k}={v * 100:.1f}" if k != "cv_C" else f"C*={v:g}" for k, v in s.items()), flush=True)
    path = RESULTS / "penalty.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(merged | out, indent=2))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
