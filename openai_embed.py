"""OpenAI text-embedding-3-large + LR on the six text datasets, to compare with BGE-M3.

Same train and test sets as curve.py (toxic comments) and more.py (the other five). Embeddings
are cached in data/<dataset>_openai.npz by row id; results go to results/openai.json.
Needs OPENAI_API_KEY.
"""

import asyncio
import json
import os

import httpx
import numpy as np
from sklearn.linear_model import LogisticRegression

from common import DATA, RESULTS
from curve import load_curve
from more import SPECS

MODEL = "text-embedding-3-large"
PRICE = 0.13  # USD per million tokens, the list price for text-embedding-3-large
BATCH = 256


async def embed_texts(client: httpx.AsyncClient, df, cache: str, usage: dict) -> np.ndarray:
    path = DATA / f"{cache}.npz"
    cached = dict(np.load(path)) if path.exists() else {}
    missing = [(r, t) for r, t in zip(df.row, df.text) if str(r) not in cached]
    for i in range(0, len(missing), BATCH):
        chunk = missing[i : i + BATCH]
        for attempt in range(6):
            r = await client.post("https://api.openai.com/v1/embeddings", json={"model": MODEL, "input": [t for _, t in chunk]})
            if r.status_code not in (429, 500, 502, 503):
                break
            await asyncio.sleep(2**attempt)
        r.raise_for_status()
        body = r.json()
        usage["tokens"] = usage.get("tokens", 0) + body["usage"]["total_tokens"]
        cached.update({str(row): np.array(d["embedding"], dtype=np.float32) for (row, _), d in zip(chunk, body["data"])})
    if missing:
        np.savez(path, **cached)
    return np.stack([cached[str(r)] for r in df.row])


def acc(Xtr, ytr, Xte, yte) -> float:
    return float((LogisticRegression(C=1.0, max_iter=5000).fit(Xtr, ytr).predict(Xte) == yte).mean())


async def main():
    path = RESULTS / "openai.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    loaders = {"civil": load_curve} | {s.name: s.load for s in SPECS if s.kind == "text"}
    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    async with httpx.AsyncClient(headers=headers, timeout=120) as client:
        for name, load in loaders.items():
            trains, test = load()
            usage = results.get(name, {}).get("usage", {})
            cache = f"{name}_openai"
            Ete = await embed_texts(client, test, cache, usage)
            scores = {}
            for n in sorted(trains):
                train = trains[n]
                scores[str(n)] = acc(await embed_texts(client, train, cache, usage), train.label.values, Ete, test.label.values)
                print(f"  {name} n={n}: {scores[str(n)]:.3f}", flush=True)
            results[name] = {"model": MODEL, "test_size": len(test), "accuracy": scores, "usage": usage}
            path.write_text(json.dumps(results, indent=2))
    tokens = sum(r["usage"].get("tokens", 0) for r in results.values())
    print(f"{tokens:,} tokens embedded, about ${tokens * PRICE / 1e6:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
