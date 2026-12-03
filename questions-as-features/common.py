"""Shared data loading and model clients for the concept bottleneck spike.

Data: Civil Comments (CC0), google/civil_comments validation split.
"""

import asyncio
import gzip
import hashlib
import json
import os
import random
import time
from pathlib import Path

import anthropic
import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

load_dotenv()  # CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_AI_TOKEN and ANTHROPIC_API_KEY, from the environment or .env
# Credentials are only needed for API calls; everything else runs from the cached results.
ACCOUNT = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
TOKEN = os.environ.get("CLOUDFLARE_AI_TOKEN", "")
BASE = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/run"
EMBED = "@cf/baai/bge-m3"
EMBED_IMG = "@cf/google/embeddinggemma-2"
LLM = os.environ.get("CBM_LLM", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
CLAUDE = "claude-haiku-5-5"

DATA = Path("data")
RESULTS = Path("results")
TASK = "Decide whether an online news comment is toxic: rude, disrespectful or unreasonable enough to make someone leave a discussion."
DIRECT_Q = "Is this comment toxic: rude, disrespectful or unreasonable enough to make someone leave a discussion?"
CONCURRENCY = 16

# USD per million input tokens (docs, 2026-12). Clef bills input only.
CLEF_PRICE = {"clef-flash": 0.038, "clef": 0.24}
CLAUDE_PRICE_IN, CLAUDE_PRICE_OUT = 0.10, 0.50


def load_sample(n_per_class=450, test_size=500, seed=0):
    df = pd.read_parquet(DATA / "civil_comments_validation.parquet")
    df = df[df.text.str.len().between(20, 1500)]
    toxic = df[df.toxicity >= 0.5].sample(n_per_class, random_state=seed)
    borderline = df[df.toxicity.between(0.1, 0.5, inclusive="left")].sample(n_per_class, random_state=seed)
    s = pd.concat([toxic, borderline]).assign(label=lambda d: (d.toxicity >= 0.5).astype(int))
    s = s.reset_index(names="row")[["row", "text", "toxicity", "label"]]
    return train_test_split(s, test_size=test_size, stratify=s.label, random_state=seed)


def cf_client() -> httpx.AsyncClient:
    if not (ACCOUNT and TOKEN):
        raise RuntimeError("Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_AI_TOKEN (a Workers AI token) to call Workers AI.")
    return httpx.AsyncClient(headers={"Authorization": f"Bearer {TOKEN}"}, timeout=120)


async def cf_run(client: httpx.AsyncClient, model: str, payload: dict) -> tuple[dict, float]:
    """Call a Workers AI model with retries. Returns (result, seconds for the successful call).

    Workers AI reports its per-minute limit as error code 3021, not always as HTTP 429.
    """
    for attempt in range(10):
        t0 = time.perf_counter()
        r = await client.post(f"{BASE}/{model}", json=payload)
        dt = time.perf_counter() - t0
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        codes = {e.get("code") for e in body.get("errors") or []}
        if 4006 in codes:  # daily free allocation used up: retrying cannot help
            break
        rate_limited = r.status_code == 429 or 3021 in codes
        if r.status_code < 500 and not rate_limited:
            break
        await asyncio.sleep(min(60, 2**attempt) + random.random())
    if not body.get("success"):
        raise RuntimeError(f"{model} error (HTTP {r.status_code}): {body.get('errors')}")
    return body["result"], dt


def qkey(q: str) -> str:
    return hashlib.sha1(q.encode()).hexdigest()[:12]


def parse_noul(a: dict) -> float:
    return float(a["noul"])


def usage_tokens(usage: dict) -> int:
    return int(usage["input_tokens"])


class Clef:
    """Clef yes/no scorer with an on-disk cache keyed by (row, question), one file per model."""

    def __init__(self, client: httpx.AsyncClient, name: str = "clef-flash", dataset: str = ""):
        self.client = client
        self.name = name
        self.price = CLEF_PRICE[name]
        self.cache_file = DATA / f"{dataset}{name}_cache.jsonl"
        self.sem = asyncio.Semaphore(CONCURRENCY)
        self.cache: dict[tuple[int, str], float] = {}
        self.tokens = 0
        # Caches over GitHub's 100 MB file limit are committed gzipped; new answers go to the plain file.
        packed = self.cache_file.with_suffix(".jsonl.gz")
        if packed.exists():
            for line in gzip.open(packed, "rt"):
                r = json.loads(line)
                self.cache[(r["row"], r["q"])] = r["p"]
        if self.cache_file.exists():
            for line in self.cache_file.open():
                r = json.loads(line)
                self.cache[(r["row"], r["q"])] = r["p"]

    async def ask(self, text: str, questions: list[str], image: str | None = None) -> tuple[list[float], float, int]:
        """Uncached call; `image` is an optional data URL. Returns (probabilities, seconds, input tokens)."""
        payload = {
            "model": self.name,
            "state": text,
            "questions": {qkey(q): {"type": "noul", "instructions": q} for q in questions},
        }
        if image:
            payload["images"] = [image]
        result, dt = await cf_run(self.client, f"@cf/cloudflare/{self.name}", payload)
        n = usage_tokens(result["usage"])
        self.tokens += n
        return [parse_noul(result["answers"][qkey(q)]) for q in questions], dt, n

    async def _fill(self, row: int, text: str, questions: list[str], image: str | None) -> None:
        async with self.sem:
            probs, _, _ = await self.ask(text, questions, image)
        with self.cache_file.open("a") as f:
            for q, p in zip(questions, probs):
                self.cache[(row, qkey(q))] = p
                f.write(json.dumps({"row": row, "q": qkey(q), "p": p}) + "\n")

    async def score(self, df: pd.DataFrame, questions: list[str]) -> np.ndarray:
        """Return a (len(df), len(questions)) matrix of P(yes). Only uncached pairs are sent.

        `df` needs `row` and `text` columns, and an `image` column of data URLs for image data.
        """
        jobs = []
        images = df.image if "image" in df else [None] * len(df)
        for row, text, image in zip(df.row, df.text, images):
            missing = [q for q in questions if (row, qkey(q)) not in self.cache]
            for i in range(0, len(missing), 64):
                jobs.append(self._fill(row, text, missing[i : i + 64], image))
        if jobs:
            print(f"  scoring {len(jobs)} {self.name} calls", flush=True)
            await asyncio.gather(*jobs)
        return np.array([[self.cache[(row, qkey(q))] for q in questions] for row in df.row])


async def embed(client: httpx.AsyncClient, texts: list[str]) -> tuple[np.ndarray, float]:
    """BGE-M3 embeddings for one batch. Returns (vectors, seconds)."""
    result, dt = await cf_run(client, EMBED, {"text": texts})
    return np.array(result["data"], dtype=np.float32), dt


async def embed_all(client: httpx.AsyncClient, df: pd.DataFrame, cache: str = "bge_m3", batch=50) -> np.ndarray:
    """BGE-M3 text embeddings for every row, cached in data/<cache>.npz by row id."""
    path = DATA / f"{cache}.npz"
    cached = dict(np.load(path)) if path.exists() else {}
    missing = [(r, t) for r, t in zip(df.row, df.text) if str(r) not in cached]
    for i in range(0, len(missing), batch):
        chunk = missing[i : i + batch]
        vecs, _ = await embed(client, [t for _, t in chunk])
        cached.update({str(r): v for (r, _), v in zip(chunk, vecs)})
    if missing:
        np.savez(path, **cached)
    return np.stack([cached[str(r)] for r in df.row])


async def embed_images(client: httpx.AsyncClient, df: pd.DataFrame, cache: str, batch=4) -> np.ndarray:
    """EmbeddingGemma-2 image embeddings for df.image (data URLs), cached in data/<cache>.npz."""
    path = DATA / f"{cache}.npz"
    cached = dict(np.load(path)) if path.exists() else {}
    missing = [(r, u) for r, u in zip(df.row, df.image) if str(r) not in cached]
    sem = asyncio.Semaphore(8)

    async def one(chunk):
        msgs = [[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}}]}] for _, u in chunk]
        async with sem:
            result, _ = await cf_run(client, EMBED_IMG, {"messages": msgs})
        for (r, _), d in zip(chunk, result["data"]):
            cached[str(r)] = np.array(d["embedding"], dtype=np.float32)

    try:
        await asyncio.gather(*(one(missing[i : i + batch]) for i in range(0, len(missing), batch)))
    finally:
        if missing:
            np.savez(path, **cached)
    return np.stack([cached[str(r)] for r in df.row])


def parse_choice(answer: dict, names: list[str]) -> list[float]:
    probs = answer["probabilities"]
    return [float(probs[n]) for n in names]


async def choice_probs(client: httpx.AsyncClient, df: pd.DataFrame, question: dict, names: list[str], cache: str) -> np.ndarray:
    """Clef-flash zero-shot: one choice question per row (df.text as state, df.image if present).

    Returns a (len(df), len(names)) matrix of probabilities. The cache file name includes a hash of
    the question, so changing the question or its options never reuses old answers.
    """
    path = DATA / f"{cache}_{qkey(json.dumps(question, sort_keys=True))}_cache.jsonl"
    cached = {}
    if path.exists():
        for line in path.open():
            r = json.loads(line)
            cached[r["row"]] = r["p"]
    sem = asyncio.Semaphore(CONCURRENCY)
    images = df.image if "image" in df else [None] * len(df)

    async def one(row, text, image):
        payload = {"model": "clef-flash", "state": text, "questions": {"q": question}}
        if image:
            payload["images"] = [image]
        async with sem:
            result, _ = await cf_run(client, "@cf/cloudflare/clef-flash", payload)
        cached[row] = parse_choice(result["answers"]["q"], names)
        with path.open("a") as f:
            f.write(json.dumps({"row": int(row), "p": cached[row]}) + "\n")

    missing = [(r, t, i) for r, t, i in zip(df.row, df.text, images) if r not in cached]
    if missing:
        print(f"  scoring {len(missing)} clef-flash choice calls", flush=True)
        await asyncio.gather(*(one(*m) for m in missing))
    return np.array([cached[r] for r in df.row])


class ClaudeJudge:
    """Asks Claude directly whether a comment is toxic."""

    system = f"{TASK}\nReply with exactly one word: TOXIC or OK."

    def __init__(self):
        self.client = anthropic.AsyncAnthropic()
        self.sem = asyncio.Semaphore(8)
        self.tokens_in = self.tokens_out = 0

    async def ask(self, text: str) -> tuple[int, float]:
        async with self.sem:
            t0 = time.perf_counter()
            r = await self.client.messages.create(
                model=CLAUDE,
                max_tokens=2048,
                output_config={"effort": "low"},
                system=self.system,
                messages=[{"role": "user", "content": text}],
            )
            dt = time.perf_counter() - t0
        self.tokens_in += r.usage.input_tokens
        self.tokens_out += r.usage.output_tokens
        if r.stop_reason == "refusal":
            return -1, dt
        reply = "".join(b.text for b in r.content if b.type == "text").strip().upper()
        return int(reply.startswith("TOXIC")), dt

    def cost(self) -> float:
        return (self.tokens_in * CLAUDE_PRICE_IN + self.tokens_out * CLAUDE_PRICE_OUT) / 1e6
