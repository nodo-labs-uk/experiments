"""EuroSAT (MIT licence) land-use classification: Clef question bottleneck against image baselines.

10 classes, 64x64 RGB satellite images. Fixed 500-image test set (50 per class) and nested,
balanced training sets. Sizes run smallest first and results are saved after each size.
"""

import asyncio
import base64
import io
import json
import re

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression

from common import DATA, LLM, RESULTS, Clef, cf_client, cf_run, choice_probs, embed_images

SIZES = [100, 400, 1600]
CLASSES = {
    "AnnualCrop": "fields of annual crops",
    "Forest": "forest",
    "HerbaceousVegetation": "herbaceous vegetation, such as meadows or scrub",
    "Highway": "a highway or major road",
    "Industrial": "industrial buildings",
    "Pasture": "pasture or grazing land",
    "PermanentCrop": "permanent crops, such as orchards or vineyards",
    "Residential": "residential buildings",
    "River": "a river",
    "SeaLake": "sea or lake water",
}
NAMES = list(CLASSES)
STATE = "A 64x64 pixel RGB satellite image of a patch of land in Europe (Sentinel-2, about 10 m per pixel)."
TEST_OFFSET = 100_000  # keeps test row ids apart from train row ids in the caches
N_QUESTIONS = 24


def data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def load():
    raw = {s: pd.read_parquet(DATA / "eurosat" / f"{s}.parquet") for s in ("train", "test")}
    test = raw["test"].groupby("label").sample(50, random_state=0)
    test = test.assign(row=test.index + TEST_OFFSET)
    pool = raw["train"].groupby("label").sample(max(SIZES) // 10, random_state=1)
    pool = pool.assign(row=pool.index, rank=pool.groupby("label").cumcount())
    trains = {n: pool[pool["rank"] < n // 10] for n in SIZES}

    def tidy(df):
        jpeg = df.image.map(lambda d: d["bytes"])
        return pd.DataFrame({"row": df.row.values, "label": df.label.values, "jpeg": jpeg.values, "image": jpeg.map(data_url).values, "text": STATE})

    return {n: tidy(t) for n, t in trains.items()}, tidy(test)


def colour_features(jpeg: bytes) -> np.ndarray:
    px = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.float32) / 255
    hist = [np.histogram(px[..., c], bins=8, range=(0, 1))[0] / px[..., c].size for c in range(3)]
    return np.concatenate(hist + [px.mean((0, 1)), px.std((0, 1))])


QUESTION = {"type": "choice", "instructions": "What is the main land use shown in this satellite image?", "criteria": CLASSES}


async def get_questions(client) -> list[str]:
    path = RESULTS / "eurosat_questions.json"
    if path.exists():
        return json.loads(path.read_text())
    classes = "\n".join(f"- {c}: {d}" for c, d in CLASSES.items())
    prompt = f"""A small vision model will look at a 64x64 pixel RGB satellite image (Sentinel-2,
about 10 m per pixel) and answer yes/no questions with a probability. A linear classifier
will combine the answers to tell these land-use classes apart:
{classes}

Write {N_QUESTIONS} yes/no questions about what is visible in the image (colours, textures,
shapes, patterns, water, buildings, roads). Do not name the classes in the questions.
Include questions that separate the easily confused pairs: AnnualCrop vs PermanentCrop vs
Pasture vs HerbaceousVegetation, Highway vs River, Industrial vs Residential.

Reply with only a JSON array of {N_QUESTIONS} question strings."""
    result, _ = await cf_run(client, LLM, {"messages": [{"role": "user", "content": prompt}], "max_tokens": 2048, "temperature": 0.7})
    text = result["choices"][0]["message"]["content"]
    questions = [q.strip() for q in json.loads(re.search(r"\[.*\]", text, re.S).group(0)) if isinstance(q, str)][:N_QUESTIONS]
    path.write_text(json.dumps(questions, indent=2))
    return questions


def acc(Xtr, ytr, Xte, yte) -> float:
    return float((LogisticRegression(C=1.0, max_iter=5000).fit(Xtr, ytr).predict(Xte) == yte).mean())


async def main():
    RESULTS.mkdir(exist_ok=True)
    trains, test = load()
    yte = test.label.values
    results: dict[str, dict] = {}

    def record(method, n, value):
        results.setdefault(method, {})[str(n)] = value
        print(f"  n={n}  {method}: {value:.3f}", flush=True)

    async with cf_client() as client:
        questions = await get_questions(client)
        print("questions:\n  " + "\n  ".join(questions))
        clef = Clef(client, dataset="eurosat_")
        Cte = np.stack(test.jpeg.map(colour_features))
        try:
            Pte = await choice_probs(client, test, QUESTION, NAMES, "eurosat_choice")
            record("Clef-flash 10-way choice, zero-shot", 0, float((Pte.argmax(1) == yte).mean()))
            Ete = await embed_images(client, test, "eurosat_gemma")
            Qte = await clef.score(test, questions)
            for n in SIZES:
                train = trains[n]
                ytr = train.label.values
                record("Colour histogram + LR", n, acc(np.stack(train.jpeg.map(colour_features)), ytr, Cte, yte))
                record("EmbeddingGemma-2 + LR", n, acc(await embed_images(client, train, "eurosat_gemma"), ytr, Ete, yte))
                Ptr = await choice_probs(client, train, QUESTION, NAMES, "eurosat_choice")
                record("Clef-flash choice probabilities + LR", n, acc(Ptr, ytr, Pte, yte))
                Qtr = await clef.score(train, questions)
                record(f"Clef-flash {len(questions)} questions + LR", n, acc(Qtr, ytr, Qte, yte))
                record(f"Clef-flash {len(questions)} questions + choice + LR", n, acc(np.hstack([Qtr, Ptr]), ytr, np.hstack([Qte, Pte]), yte))
        except RuntimeError as e:
            print(f"stopped: {str(e)[:200]}")
        finally:
            (RESULTS / "eurosat.json").write_text(json.dumps({"questions": questions, "results": results, "clef_tokens": clef.tokens}, indent=2))

    print("\n| Method | " + " | ".join(f"n={n}" for n in SIZES) + " |")
    print("|---|" + "---|" * len(SIZES))
    for method, row in results.items():
        print(f"| {method} | " + " | ".join(f"{row[str(n)]:.3f}" if str(n) in row else ("zero-shot " + f"{row['0']:.3f}" if "0" in row and n == SIZES[0] else "-") for n in SIZES) + " |")


if __name__ == "__main__":
    asyncio.run(main())
