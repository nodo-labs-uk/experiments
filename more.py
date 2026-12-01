"""The same comparison on four more datasets, to check the Civil Comments and EuroSAT results hold.

Text: Amazon review polarity (Apache-2.0), Banking77 card intents (CC BY 4.0), GoEmotions
negative emotions (Apache-2.0), Measuring Hate Speech (CC BY 4.0), IBM Argument Quality 30k
(CC BY 3.0). The last three have crowd-defined labels, like Civil Comments.
Images: Fashion-MNIST (MIT), Beans leaf disease (MIT).

For each dataset: simple baseline (TF-IDF or colour histogram) + LR, embeddings + LR, Clef-flash's
direct choice question zero-shot, its choice probabilities + LR, 24 LLM-written yes/no questions
+ LR, and questions + choice probabilities + LR. Training sets are nested and class-balanced; the
test set is fixed. Results go to results/more.json after every training size.
"""

import asyncio
import base64
import io
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import DATA, LLM, RESULTS, Clef, cf_client, cf_run, choice_probs, embed_all, embed_images

MORE = DATA / "more"
TEST_OFFSET = 1_000_000  # keeps test row ids apart from train row ids in the caches
N_QUESTIONS = 24


@dataclass
class Spec:
    name: str
    kind: str  # "text" or "image"
    classes: dict[str, str]  # class name -> one-line description, in label order
    choice: str  # the zero-shot choice question
    subject: str  # what the model looks at, for the question-writing prompt
    load: Callable[[], tuple[dict[int, pd.DataFrame], pd.DataFrame]]
    sizes: list[int] = field(default_factory=list)


def balanced(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """A class-balanced sample, ordered so that the first k per class form a nested subset."""
    s = df.groupby("label").sample(per_class, random_state=seed)
    return s.assign(rank=s.groupby("label").cumcount())


def nested(pool: pd.DataFrame, sizes: list[int], n_classes: int) -> dict[int, pd.DataFrame]:
    return {n: pool[pool["rank"] < n // n_classes] for n in sizes}


def data_url(raw: bytes) -> str:
    fmt = Image.open(io.BytesIO(raw)).format.lower()
    return f"data:image/{fmt};base64," + base64.b64encode(raw).decode()


def tidy_images(df: pd.DataFrame, state: str) -> pd.DataFrame:
    raw = df.image.map(lambda d: d["bytes"])
    return pd.DataFrame({"row": df.row.values, "label": df.label.values, "raw": raw.values, "image": raw.map(data_url).values, "text": state})


# Amazon reviews: binary sentiment. Train and test both come from the published test file, disjoint.
def load_amazon():
    df = pd.read_parquet(MORE / "amazon_test.parquet")
    df = df.assign(text=df.title.fillna("") + ": " + df.content.fillna(""))
    df = df[df.text.str.len().between(40, 1500)]
    test = balanced(df, 250, 0)
    pool = balanced(df.drop(test.index), 800, 1)
    fix = lambda d, off: pd.DataFrame({"row": d.index + off, "label": d.label.values, "text": d.text.values})
    return {n: fix(t, 0) for n, t in nested(pool, [100, 400, 1600], 2).items()}, fix(test, TEST_OFFSET)


# Banking77: 10 card-related intents that are easy to confuse.
BANKING = {  # label id in the dataset -> (name, description); new labels follow this order
    11: ("card_arrival", "asks whether or when a card they ordered has arrived"),
    12: ("card_delivery_estimate", "asks how long card delivery takes"),
    14: ("card_not_working", "says their card does not work"),
    16: ("card_payment_not_recognised", "sees a card payment they do not recognise"),
    18: ("card_swallowed", "says an ATM kept or swallowed their card"),
    22: ("compromised_card", "thinks their card details were stolen or misused"),
    15: ("card_payment_fee_charged", "asks why they were charged a fee for a card payment"),
    25: ("declined_card_payment", "says a card payment was declined"),
    41: ("lost_or_stolen_card", "has lost their card or had it stolen"),
    45: ("pending_card_payment", "asks why a card payment is still pending"),
}


def load_banking():
    ids = list(BANKING)
    remap = {old: new for new, old in enumerate(ids)}
    raw = {s: pd.read_parquet(MORE / f"banking77_{s}.parquet") for s in ("train", "test")}
    raw = {s: d[d.label.isin(ids)].assign(label=lambda x: x.label.map(remap)) for s, d in raw.items()}
    test = balanced(raw["test"], 40, 0)
    pool = balanced(raw["train"], 60, 1)  # card_swallowed has only 61 training messages
    fix = lambda d, off: pd.DataFrame({"row": d.index + off, "label": d.label.values, "text": d.text.values})
    return {n: fix(t, 0) for n, t in nested(pool, [100, 300, 600], 10).items()}, fix(test, TEST_OFFSET)


# GoEmotions: Reddit comments with exactly one of six negative emotions that are easy to confuse.
EMOTIONS = {  # label id in the dataset -> (name, description); new labels follow this order
    2: ("anger", "anger: strong displeasure or hostility"),
    3: ("annoyance", "annoyance: mild irritation"),
    6: ("confusion", "confusion: not understanding something"),
    9: ("disappointment", "disappointment: sadness that hopes or expectations were not met"),
    10: ("disapproval", "disapproval: thinking something is wrong or bad"),
    11: ("disgust", "disgust: revulsion at something offensive or unpleasant"),
}


def load_goemotions():
    ids = list(EMOTIONS)
    remap = {old: new for new, old in enumerate(ids)}

    def single(split):
        d = pd.read_parquet(MORE / f"goemotions_{split}.parquet")
        d = d[d.labels.map(len) == 1].assign(label=lambda x: x.labels.map(lambda v: v[0]))
        return d[d.label.isin(ids)].assign(label=lambda x: x.label.map(remap))

    held = pd.concat([single("test"), single("validation").rename(index=lambda i: i + 100_000)])
    test = balanced(held, 80, 0)
    pool = balanced(single("train"), 300, 1)
    fix = lambda d, off: pd.DataFrame({"row": d.index + off, "label": d.label.values, "text": d.text.values})
    return {n: fix(t, 0) for n, t in nested(pool, [120, 480, 1800], 6).items()}, fix(test, TEST_OFFSET)


# Measuring Hate Speech: crowd-scored comments. Hate speech (score > 0.5) against borderline
# comments (-1 to 0.5), the same shape as the Civil Comments task.
def load_hatespeech():
    h = pd.read_parquet(MORE / "hatespeech.parquet")
    g = h.groupby("comment_id").agg(text=("text", "first"), score=("hate_speech_score", "first")).reset_index(drop=True)
    g = g[g.text.str.len().between(20, 1500)]
    g = g[(g.score > 0.5) | g.score.between(-1, 0.5)].assign(label=lambda d: (d.score > 0.5).astype(int))
    test = balanced(g, 250, 0)
    pool = balanced(g.drop(test.index), 800, 1)
    fix = lambda d, off: pd.DataFrame({"row": d.index + off, "label": d.label.values, "text": d.text.values})
    return {n: fix(t, 0) for n, t in nested(pool, [100, 400, 1600], 2).items()}, fix(test, TEST_OFFSET)


# IBM Argument Quality 30k: is the argument above or below the median quality score (WA) of the
# training set? Annotators answered "would you recommend a friend to use this argument as is in a
# speech supporting or contesting the topic?"
def load_argq():
    raw = {s: pd.read_csv(MORE / f"argq_{s}.csv") for s in ("train", "test")}
    median = raw["train"].WA.median()
    raw = {s: d.assign(label=(d.WA >= median).astype(int), text="Topic: " + d.topic + "\nArgument: " + d.argument) for s, d in raw.items()}
    test = balanced(raw["test"], 250, 0)
    pool = balanced(raw["train"], 800, 1)
    fix = lambda d, off: pd.DataFrame({"row": d.index + off, "label": d.label.values, "text": d.text.values})
    return {n: fix(t, 0) for n, t in nested(pool, [100, 400, 1600], 2).items()}, fix(test, TEST_OFFSET)


FASHION_STATE ="A 28x28 pixel greyscale photo of a single clothing item or accessory on a black background."


def load_fashion():
    raw = {s: pd.read_parquet(MORE / f"fashion_{s}.parquet") for s in ("train", "test")}
    test = balanced(raw["test"], 50, 0)
    pool = balanced(raw["train"], 160, 1)
    trains = nested(pool.assign(row=pool.index), [100, 400, 1600], 10)
    return {n: tidy_images(t, FASHION_STATE) for n, t in trains.items()}, tidy_images(test.assign(row=test.index + TEST_OFFSET), FASHION_STATE)


BEANS_STATE = "A photo of a bean plant leaf taken in a field in Uganda."


def load_beans():
    raw = {s: pd.read_parquet(MORE / f"beans_{s}.parquet").rename(columns={"labels": "label"}) for s in ("train", "validation", "test")}
    test = pd.concat([raw["validation"], raw["test"].set_index(raw["test"].index + 10_000)])
    pool = balanced(raw["train"], 300, 1)
    trains = nested(pool.assign(row=pool.index), [90, 360, 900], 3)
    return {n: tidy_images(t, BEANS_STATE) for n, t in trains.items()}, tidy_images(test.assign(row=test.index + TEST_OFFSET), BEANS_STATE)


SPECS = [
    Spec("amazon", "text", {"negative": "a negative review", "positive": "a positive review"},
         "Is this product review positive or negative?", "a short Amazon product review (title and text)", load_amazon),
    Spec("banking", "text", {name: desc for name, desc in BANKING.values()},
         "What is the customer asking their bank about?", "a short message from a bank customer to customer support", load_banking),
    Spec("goemotions", "text", {name: desc for name, desc in EMOTIONS.values()},
         "Which emotion does this comment mainly express?", "a short Reddit comment", load_goemotions),
    Spec("hatespeech", "text",
         {"borderline": "not hate speech: it may be rude, negative or about a group, but it does not attack people for who they are",
          "hate_speech": "hate speech: it attacks, demeans or dehumanises people because of their identity"},
         "Is this comment hate speech?", "a social media comment", load_hatespeech),
    Spec("argq", "text",
         {"low": "most people would not recommend using this argument as is in a speech on the topic",
          "high": "most people would recommend using this argument as is in a speech on the topic"},
         "Would you recommend a friend to use this argument as is in a speech supporting or contesting the topic?",
         "an argument for or against a debate topic", load_argq),
    Spec("fashion", "image", {"T-shirt/top": "a T-shirt or top", "Trouser": "trousers", "Pullover": "a pullover jumper",
         "Dress": "a dress", "Coat": "a coat", "Sandal": "a sandal", "Shirt": "a shirt", "Sneaker": "a trainer or sneaker",
         "Bag": "a bag", "Ankle boot": "an ankle boot"},
         "Which kind of clothing item or accessory is shown?", FASHION_STATE.lower().rstrip("."), load_fashion),
    Spec("beans", "image", {"angular_leaf_spot": "angular leaf spot disease", "bean_rust": "bean rust disease", "healthy": "a healthy leaf"},
         "What condition does this bean leaf show?", BEANS_STATE.lower().rstrip("."), load_beans),
]


async def get_questions(client, spec: Spec) -> list[str]:
    path = RESULTS / f"{spec.name}_questions.json"
    if path.exists():
        return json.loads(path.read_text())
    classes = "\n".join(f"- {c}: {d}" for c, d in spec.classes.items())
    look = "what is visible in the image (colours, shapes, textures, patterns)" if spec.kind == "image" else "what the text says or how it says it"
    prompt = f"""A small model will look at {spec.subject} and answer yes/no questions with a
probability. A linear classifier will combine the answers to tell these classes apart:
{classes}

Write {N_QUESTIONS} yes/no questions about {look}. Do not name the classes in the questions.
Include questions that separate the classes that are easy to confuse. Every question must have
a clear yes: never ask "is it A or B?".

Reply with only a JSON array of {N_QUESTIONS} question strings."""
    result, _ = await cf_run(client, LLM, {"messages": [{"role": "user", "content": prompt}], "max_tokens": 2048, "temperature": 0.7})
    text = result["choices"][0]["message"]["content"]
    questions = [q.strip() for q in json.loads(re.search(r"\[.*\]", text, re.S).group(0)) if isinstance(q, str)][:N_QUESTIONS]
    path.write_text(json.dumps(questions, indent=2))
    return questions


def colour_features(raw: bytes) -> np.ndarray:
    px = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32) / 255
    hist = [np.histogram(px[..., c], bins=8, range=(0, 1))[0] / px[..., c].size for c in range(3)]
    return np.concatenate(hist + [px.mean((0, 1)), px.std((0, 1))])


def acc(Xtr, ytr, Xte, yte) -> float:
    return float((LogisticRegression(C=1.0, max_iter=5000).fit(Xtr, ytr).predict(Xte) == yte).mean())


async def run(client, spec: Spec, all_results: dict) -> None:
    trains, test = spec.load()
    sizes = sorted(trains)
    names = list(spec.classes)
    yte = test.label.values
    res = all_results.setdefault(spec.name, {"test_size": len(test), "classes": len(names), "results": {}})["results"]

    def record(method, n, value):
        res.setdefault(method, {})[str(n)] = value
        print(f"  {spec.name} n={n}  {method}: {value:.3f}", flush=True)

    questions = await get_questions(client, spec)
    res["questions"] = questions
    print(f"{spec.name}: {len(test)} test, sizes {sizes}, {len(questions)} questions", flush=True)
    clef = Clef(client, dataset=f"{spec.name}_")
    question = {"type": "choice", "instructions": spec.choice, "criteria": spec.classes}
    Pte = await choice_probs(client, test, question, names, f"{spec.name}_choice")
    record("Clef-flash choice, zero-shot", 0, float((Pte.argmax(1) == yte).mean()))
    if spec.kind == "text":
        Ete = await embed_all(client, test, cache=f"{spec.name}_bge_m3")
    else:
        Ete = await embed_images(client, test, f"{spec.name}_gemma")
        Cte = np.stack(test.raw.map(colour_features))
    Qte = await clef.score(test, questions)
    for n in sizes:
        train = trains[n]
        ytr = train.label.values
        if spec.kind == "text":
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            record("TF-IDF + LR", n, acc(vec.fit_transform(train.text), ytr, vec.transform(test.text), yte))
            record("BGE-M3 + LR", n, acc(await embed_all(client, train, cache=f"{spec.name}_bge_m3"), ytr, Ete, yte))
        else:
            record("Colour histogram + LR", n, acc(np.stack(train.raw.map(colour_features)), ytr, Cte, yte))
            record("EmbeddingGemma-2 + LR", n, acc(await embed_images(client, train, f"{spec.name}_gemma"), ytr, Ete, yte))
        Ptr = await choice_probs(client, train, question, names, f"{spec.name}_choice")
        record("Clef-flash choice probabilities + LR", n, acc(Ptr, ytr, Pte, yte))
        Qtr = await clef.score(train, questions)
        record("Clef-flash 24 questions + LR", n, acc(Qtr, ytr, Qte, yte))
        record("Clef-flash 24 questions + choice + LR", n, acc(np.hstack([Qtr, Ptr]), ytr, np.hstack([Qte, Pte]), yte))
        (RESULTS / "more.json").write_text(json.dumps(all_results, indent=2))
    all_results[spec.name]["clef_tokens"] = clef.tokens


async def main():
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "more.json"
    all_results = json.loads(path.read_text()) if path.exists() else {}
    only = set(sys.argv[1:])
    async with cf_client() as client:
        for spec in SPECS:
            if only and spec.name not in only:
                continue
            try:
                await run(client, spec, all_results)
            except RuntimeError as e:
                print(f"{spec.name} stopped: {str(e)[:200]}", flush=True)
            path.write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
