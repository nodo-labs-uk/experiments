"""OpenAI gpt-6-luna and gpt-6.2-sol as zero-shot classifiers on all nine test sets.

Same prompt, class list and structured output as claude_zero.py, at low reasoning effort. These
two match Haiku and Sonnet on price; we skipped the top tier on cost. Results go to
results/openai_zero.json.
"""

import asyncio
import json
import os
import time

import httpx
import numpy as np

from claude_zero import datasets
from common import DATA, RESULTS

MODELS = {  # USD per million tokens: input, cached input, output (OpenAI pricing page, 2026-12)
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.2-sol": (2.0, 0.10, 10.0),
}
CACHE = DATA / "openai_cache.jsonl"


def content(row) -> list[dict]:
    parts = []
    if "image" in row and isinstance(row["image"], str):
        parts.append({"type": "input_image", "image_url": row["image"]})
    parts.append({"type": "input_text", "text": row["text"]})
    return parts


async def call(client: httpx.AsyncClient, model: str, system: str, row, schema: dict, cache_key: str | None = None) -> dict:
    """One structured-output request. Returns the parsed output (or None), tokens and time."""
    body = {
        "model": model,
        "instructions": system,
        "input": [{"role": "user", "content": content(row)}],
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_schema", "name": "answer", "strict": True, "schema": schema}},
    }
    if cache_key:
        body["prompt_cache_key"] = cache_key
    t0 = time.perf_counter()
    for attempt in range(8):
        r = await client.post("https://api.openai.com/v1/responses", json=body)
        if r.status_code not in (429, 500, 502, 503) or "insufficient_quota" in r.text:
            break
        await asyncio.sleep(2**attempt)
    if r.status_code != 200:
        return {"out_json": None, "error": r.text[:200], "in": 0, "cached": 0, "out": 0, "dt": 0.0}
    d = r.json()
    text = "".join(c.get("text", "") for o in d["output"] if o["type"] == "message" for c in o["content"])
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    u = d["usage"]
    return {"out_json": parsed, "in": u["input_tokens"], "cached": u["input_tokens_details"].get("cached_tokens", 0),
            "out": u["output_tokens"], "dt": time.perf_counter() - t0}


def usd(rec: dict, model: str) -> float:
    p_in, p_cached, p_out = MODELS[model]
    return ((rec["in"] - rec["cached"]) * p_in + rec["cached"] * p_cached + rec["out"] * p_out) / 1e6


class Runner:
    def __init__(self, cache_path=CACHE):
        self.path = cache_path
        self.client = httpx.AsyncClient(headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}, timeout=180)
        self.sem = asyncio.Semaphore(32)
        self.cache: dict[tuple, dict] = {}
        if self.path.exists():
            for line in self.path.open():
                r = json.loads(line)
                self.cache[(r["dataset"], r["model"], r["row"])] = r

    async def ask(self, dataset, model, row, system, names, cache_key=None) -> dict:
        key = (dataset, model, int(row["row"]))
        if key in self.cache:
            return self.cache[key]
        schema = {"type": "object", "properties": {"label": {"type": "string", "enum": names}}, "required": ["label"], "additionalProperties": False}
        async with self.sem:
            rec = await call(self.client, model, system, row, schema, cache_key)
        parsed = rec.pop("out_json")
        rec["pred"] = parsed.get("label") if isinstance(parsed, dict) else None
        rec.update(dataset=dataset, model=model, row=int(row["row"]))
        if not rec.get("error"):  # failed calls are retried on the next run
            self.cache[key] = rec
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec


def summarise(recs, labels, names, model) -> dict:
    correct = [r["pred"] is not None and names.index(r["pred"]) == y for r, y in zip(recs, labels)]
    return {
        "accuracy": float(np.mean(correct)),
        "n": len(recs),
        "errors": sum(1 for r in recs if r.get("error")),
        "usd": sum(usd(r, model) for r in recs),
    }


async def main():
    out_path = RESULTS / "openai_zero.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    runner = Runner()
    for name, test, classes, question, subject in datasets():
        names = list(classes)
        options = "\n".join(f"- {c}: {d}" for c, d in classes.items())
        system = f"You classify {subject}. {question}\n\nOptions:\n{options}\n\nAnswer with the option name only."
        rows = test.to_dict("records")
        all_recs = await asyncio.gather(*(asyncio.gather(*(runner.ask(name, m, row, system, names) for row in rows)) for m in MODELS))
        for model, recs in zip(MODELS, all_recs):
            res = summarise(recs, test.label, names, model)
            out.setdefault(name, {})[model] = res
            out_path.write_text(json.dumps(out, indent=2))
            print(f"{name:10s} {model:12s} acc {res['accuracy']:.3f}  errors {res['errors']}  ${res['usd']:.2f}", flush=True)
    print(f"total ${sum(r['usd'] for d in out.values() for r in d.values()):.2f}")


if __name__ == "__main__":
    asyncio.run(main())
