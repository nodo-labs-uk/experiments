"""Learning curve on Civil Comments: how each method improves with more training comments.

Same 500 test comments as compare.py. Training sets are nested and balanced (100 within 400
within 1,600 within 6,400). Sizes run smallest first and results are saved after each size,
so a Workers AI limit part-way still leaves the finished sizes.
"""

import asyncio
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import DATA, DIRECT_Q, RESULTS, Clef, cf_client, embed_all, load_sample

SIZES = [100, 400, 1600, 6400]


def load_curve():
    _, test = load_sample()
    df = pd.read_parquet(DATA / "civil_comments_validation.parquet")
    df = df[df.text.str.len().between(20, 1500) & ~df.index.isin(test.row)]
    half = max(SIZES) // 2
    toxic = df[df.toxicity >= 0.5].sample(half, random_state=1)
    borderline = df[df.toxicity.between(0.1, 0.5, inclusive="left")].sample(half, random_state=1)
    trains = {}
    for n in SIZES:
        t = pd.concat([toxic.head(n // 2), borderline.head(n // 2)])
        trains[n] = t.assign(label=lambda d: (d.toxicity >= 0.5).astype(int)).reset_index(names="row")[["row", "text", "toxicity", "label"]]
    return trains, test


def acc(model, Xtr, ytr, Xte, yte) -> float:
    return float((model.fit(Xtr, ytr).predict(Xte) == yte).mean())


def lr():
    return LogisticRegression(C=1.0, max_iter=5000)


async def main():
    trains, test = load_curve()
    yte = test.label.values
    questions = [q["q"] for q in json.loads((RESULTS / "run.json").read_text())["best"]["questions"]]
    results: dict[str, dict[int, float]] = {}

    def record(method, n, value):
        results.setdefault(method, {})[n] = value
        print(f"  n={n:5d}  {method}: {value:.3f}", flush=True)

    async with cf_client() as client:
        clef = Clef(client)
        Ete = await embed_all(client, test)
        Dte = (await clef.score(test, [DIRECT_Q]))[:, 0]
        Qte = await clef.score(test, questions)
        for n in SIZES:
            train = trains[n]
            ytr = train.label.values
            try:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                record("TF-IDF + LR", n, acc(lr(), vec.fit_transform(train.text), ytr, vec.transform(test.text), yte))
                record("BGE-M3 + LR", n, acc(lr(), await embed_all(client, train), ytr, Ete, yte))
                Dtr = (await clef.score(train, [DIRECT_Q]))[:, 0]
                ths = np.linspace(0.05, 0.95, 91)
                th = ths[np.argmax([((Dtr >= t) == ytr).mean() for t in ths])]
                record("Clef-flash direct question", n, float(((Dte >= th) == yte).mean()))
                Qtr = await clef.score(train, questions)
                record("Clef-flash 16 questions + LR", n, acc(lr(), Qtr, ytr, Qte, yte))
                record("Clef-flash 16 questions + direct + LR", n, acc(lr(), np.hstack([Qtr, Dtr[:, None]]), ytr, np.hstack([Qte, Dte[:, None]]), yte))
            except RuntimeError as e:
                print(f"stopped at n={n}: {str(e)[:200]}")
                break
            finally:
                (RESULTS / "curve.json").write_text(json.dumps(results, indent=2))

    print("\n| Method | " + " | ".join(f"n={n}" for n in SIZES) + " |")
    print("|---|" + "---|" * len(SIZES))
    for method, row in results.items():
        print(f"| {method} | " + " | ".join(f"{row[n]:.3f}" if n in row else "-" for n in SIZES) + " |")


if __name__ == "__main__":
    asyncio.run(main())
