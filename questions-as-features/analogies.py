"""Vector arithmetic on question embeddings, compared with BGE-M3 and OpenAI text-embedding-3-large.

Every item is a short name ("Paris", "sushi"). Claude Opus 5.5 writes 64 yes/no questions about
places and their food, and Clef-flash answers them for every name.

1. Analogies: for a:b :: c:?, take b - a + c and find the nearest name, leaving out a, b and c.
   Two sets: country to capital (France:Paris :: Japan:?) and country to dish (Italy:pizza :: Japan:?).
2. Edits: start from a city, subtract and add words, and compare with setting the answers to the
   questions that name those words to 0 or 1, which only the question embedding allows.

Needs CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_AI_TOKEN, ANTHROPIC_API_KEY and OPENAI_API_KEY for the
first run; answers and embeddings are cached in data/. Results go to results/analogies.json.
"""

import asyncio
import hashlib
import json
import os
import re
from itertools import permutations

import anthropic
import httpx
import numpy as np
import pandas as pd

from common import RESULTS, Clef, cf_client, embed_all
from openai_embed import embed_texts

WRITER = "claude-opus-5-5"
N_QUESTIONS = 64

CAPITALS = {
    "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Germany": "Berlin", "Spain": "Madrid",
    "United Kingdom": "London", "Egypt": "Cairo", "Russia": "Moscow", "China": "Beijing",
    "Kenya": "Nairobi", "Argentina": "Buenos Aires", "Thailand": "Bangkok",
}
DISHES = {
    "Italy": "pizza", "Japan": "sushi", "Mexico": "tacos", "India": "curry", "United Kingdom": "fish and chips",
    "France": "croissant", "Spain": "paella", "United States": "hamburger", "Germany": "bratwurst",
    "South Korea": "kimchi", "Greece": "moussaka", "Vietnam": "pho",
}
# Extra cities so that the nearest-neighbour search has wrong answers to choose from.
OTHER_CITIES = [
    "New York", "Los Angeles", "Chicago", "Toronto", "Sydney", "Melbourne", "Mumbai", "Delhi", "Shanghai",
    "Osaka", "Kyoto", "Seoul", "Singapore", "Dubai", "Istanbul", "Lisbon", "Barcelona", "Milan", "Munich",
    "Amsterdam", "Dublin", "Edinburgh", "Manchester", "Stockholm", "Oslo", "Reykjavik", "Vienna", "Prague",
    "Athens", "Rio de Janeiro", "Sao Paulo", "Mexico City", "Lima", "Cape Town", "Lagos", "Marrakesh",
    "Hanoi", "Jakarta", "Honolulu", "Seattle", "Miami", "Vancouver", "Anchorage", "Havana",
]
OTHER_WORDS = ["rain", "sunshine", "snow", "beach", "skyscrapers", "the United States", "Britain"]
# (start, words to subtract, words to add). For the question embedding, each word is also an edit:
# the question that names it is set to 0 for a subtracted word and to 1 for an added one.
EDITS = [
    ("New York", ["the United States"], ["rain", "fish and chips"]),
    ("London", ["rain"], ["sunshine", "beach"]),
    ("Paris", ["France"], ["snow", "Russia"]),
    ("Tokyo", ["Japan"], ["the United States"]),
]
COUNTRY_Q = r"associated with (the )?(United States|United Kingdom|Spain|Japan|Russia|France|Italy|Germany|China|India|Brazil)\?"
KEYWORD = {"the United States": "United States", "beach": "beaches"}


def items() -> list[str]:
    names = [*CAPITALS, *CAPITALS.values(), *DISHES, *DISHES.values(), *OTHER_CITIES, *OTHER_WORDS]
    return list(dict.fromkeys(names))


def frame(names: list[str]) -> pd.DataFrame:
    rows = [int(hashlib.sha1(n.encode()).hexdigest()[:12], 16) for n in names]
    return pd.DataFrame({"row": rows, "text": names})


async def get_questions() -> list[str]:
    path = RESULTS / "analogy_questions.json"
    if path.exists():
        return json.loads(path.read_text())
    prompt = f"""A small model will read a short name, such as a city ("Lisbon"), a country ("Kenya"),
a dish ("paella") or a weather word ("snow"), and answer yes/no questions about it with a
probability. The answers form a vector, and we will add and subtract these vectors.

Write {N_QUESTIONS} yes/no questions that describe places and the things associated with them:
continent and country, climate and weather, coast and landscape, size and kind of city, language,
religion and history, and typical food. Include one question each for these countries: the
United States, the United Kingdom, Spain, Japan and Russia. Include questions about rain, snow,
sunshine, beaches and fish and chips. Each question must make sense for a place, a dish or a
weather word, for example "Is it associated with Asia?".

Reply with only a JSON array of {N_QUESTIONS} question strings."""
    async with anthropic.AsyncAnthropic().messages.stream(
        model=WRITER, max_tokens=16000, messages=[{"role": "user", "content": prompt}]
    ) as stream:
        r = await stream.get_final_message()
    text = "".join(b.text for b in r.content if b.type == "text")
    questions = list(dict.fromkeys(q.strip() for q in json.loads(re.search(r"\[.*\]", text, re.S).group(0))))[:N_QUESTIONS]
    path.write_text(json.dumps(questions, indent=2))
    return questions


def unit(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def nearest(v: np.ndarray, X: np.ndarray, names: list[str], exclude: set[str], pool: set[str], k=3) -> list[str]:
    sims = unit(X) @ (v / np.linalg.norm(v))
    order = [names[i] for i in np.argsort(-sims) if names[i] not in exclude and names[i] in pool]
    return order[:k]


def analogy_accuracy(X: np.ndarray, names: list[str], pairs: dict[str, str], pool: set[str]) -> tuple[float, list]:
    idx = {n: i for i, n in enumerate(names)}
    hits, misses = 0, []
    for (a, b), (c, d) in permutations(pairs.items(), 2):
        guess = nearest(X[idx[b]] - X[idx[a]] + X[idx[c]], X, names, {a, b, c}, pool, k=1)[0]
        hits += guess == d
        if guess != d:
            misses.append(f"{a}:{b} :: {c}:{guess} (want {d})")
    return round(100 * hits / (len(pairs) * (len(pairs) - 1)), 1), misses


def find(questions: list[str], keyword: str) -> int:
    matches = [i for i, q in enumerate(questions) if re.search(rf"\b{re.escape(keyword)}\b", q, re.I)]
    if not matches:
        raise SystemExit(f"no question mentions {keyword!r}")
    return matches[0]


async def main():
    names = items()
    df = frame(names)
    async with cf_client() as client:
        questions = await get_questions()
        Xq = await Clef(client, dataset="analogy_").score(df, questions)
        Xb = await embed_all(client, df, cache="analogy_bge_m3")
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}, timeout=120) as oa:
        Xo = await embed_texts(oa, df, "analogy_openai", {})
    # The questions that name a country could make the analogies easy, so also test without them.
    no_country = [i for i, q in enumerate(questions) if not re.search(COUNTRY_Q, q)]
    spaces = {"questions": Xq, f"questions without the {len(questions) - len(no_country)} country questions": Xq[:, no_country],
              "BGE-M3": Xb, "OpenAI": Xo}
    idx = {n: i for i, n in enumerate(names)}
    cities = set(CAPITALS.values()) | set(OTHER_CITIES)
    dishes = set(DISHES.values())

    res: dict = {"capitals": {}, "dishes": {}, "edits": [], "questions": questions}
    for name, X in spaces.items():
        res["capitals"][name], miss_c = analogy_accuracy(X, names, CAPITALS, cities)
        res["dishes"][name], miss_d = analogy_accuracy(X, names, DISHES, dishes)
        print(f"{name}: capitals {res['capitals'][name]}%, dishes {res['dishes'][name]}%")
        print("   e.g. missed:", miss_c[:3], miss_d[:3])

    for start, minus, plus in EDITS:
        row = {"start": start, "minus": minus, "plus": plus, "changed": []}
        v = Xq[idx[start]].copy()
        for word, value in [(m, 0.0) for m in minus] + [(p, 1.0) for p in plus]:
            j = find(questions, KEYWORD.get(word, word))
            row["changed"].append({"question": questions[j], "from": round(float(v[j]), 2), "to": value})
            v[j] = value
        row["questions: set answers"] = nearest(v, Xq, names, {start}, cities)
        for name, X in [(n, X) for n, X in spaces.items() if "without" not in n]:
            w = X[idx[start]] - sum(X[idx[m]] for m in minus) + sum(X[idx[p]] for p in plus)
            row[f"{name}: add words"] = nearest(w, X, names, {start, *minus, *plus}, cities)
        res["edits"].append(row)
        print(json.dumps(row, indent=1))
    (RESULTS / "analogies.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
