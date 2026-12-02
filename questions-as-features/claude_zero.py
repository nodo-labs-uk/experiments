"""Claude Haiku, Sonnet and Opus as zero-shot classifiers on all six test sets.

Each model sees the task question and the class list (name and one-line description), plus the
image for image tasks, and must answer with one class name (structured output). Effort is low.
No refusal fallback: a refusal counts as wrong, so each row measures one model. Latency is timed
on 50 Civil Comments test items sent one at a time. Results go to results/claude.json.
"""

import asyncio
import json
import time

import anthropic
import numpy as np

import eurosat
import more
from common import DATA, RESULTS, TASK, load_sample

MODELS = {  # USD per million tokens: input, output
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
}
CACHE = DATA / "claude_cache.jsonl"
N_PROBE = 50


def datasets():
    """(name, test frame, {class: description}, question, subject) for each dataset."""
    civil = load_sample()[1]
    yield ("civil", civil, {"not_toxic": "not toxic", "toxic": TASK.removeprefix("Decide whether an online news comment is toxic: ").rstrip(".")},
           "Is this online news comment toxic?", "online news comments")
    yield ("eurosat", eurosat.load()[1], eurosat.CLASSES, eurosat.QUESTION["instructions"], "satellite images")
    for spec in more.SPECS:
        yield (spec.name, spec.load()[1], spec.classes, spec.choice, spec.subject)


def content(row) -> list[dict]:
    parts = []
    if "image" in row and isinstance(row["image"], str):
        head, b64 = row["image"].split(",", 1)
        parts.append({"type": "image", "source": {"type": "base64", "media_type": head[5:].split(";")[0], "data": b64}})
    parts.append({"type": "text", "text": row["text"]})
    return parts


async def call(client: anthropic.AsyncAnthropic, model: str, system: str, row, schema: dict) -> dict:
    """One structured-output request. Returns parsed output (or None), refusal flag, tokens and time."""
    t0 = time.perf_counter()
    try:
        r = await client.messages.create(
            model=model,
            max_tokens=4096,
            system=system,
            messages=[{"role": "user", "content": content(row)}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        )
    except anthropic.BadRequestError as e:
        return {"out_json": None, "error": str(e)[:200], "in": 0, "out": 0, "dt": 0.0}
    parsed = None
    if r.stop_reason != "refusal":
        text = next((b.text for b in r.content if b.type == "text"), "")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
    return {"out_json": parsed, "refusal": r.stop_reason == "refusal", "in": r.usage.input_tokens, "out": r.usage.output_tokens,
            "cache_read": r.usage.cache_read_input_tokens or 0, "cache_write": r.usage.cache_creation_input_tokens or 0,
            "dt": time.perf_counter() - t0}


class Runner:
    def __init__(self):
        self.client = anthropic.AsyncAnthropic(max_retries=6)
        self.sem = asyncio.Semaphore(8)
        self.cache: dict[tuple[str, str, int], dict] = {}
        if CACHE.exists():
            for line in CACHE.open():
                r = json.loads(line)
                self.cache[(r["dataset"], r["model"], r["row"])] = r

    async def ask(self, dataset, model, row, system, names) -> dict:
        key = (dataset, model, int(row["row"]))
        if key in self.cache:
            return self.cache[key]
        schema = {"type": "object", "properties": {"label": {"type": "string", "enum": names}}, "required": ["label"], "additionalProperties": False}
        async with self.sem:
            rec = await call(self.client, model, system, row, schema)
        parsed = rec.pop("out_json")
        rec["pred"] = parsed.get("label") if isinstance(parsed, dict) else None
        rec.update(dataset=dataset, model=model, row=int(row["row"]))
        self.cache[key] = rec
        with CACHE.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


async def main():
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "claude.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    runner = Runner()
    for name, test, classes, question, subject in datasets():
        names = list(classes)
        options = "\n".join(f"- {c}: {d}" for c, d in classes.items())
        system = f"You classify {subject}. {question}\n\nOptions:\n{options}\n\nAnswer with the option name only."
        rows = test.to_dict("records")
        for model, (p_in, p_out) in MODELS.items():
            lat = []
            if name == "civil":  # latency: one at a time, uncached
                for row in rows[:N_PROBE]:
                    rec = await runner.ask(name, model, row, system, names)
                    lat.append(rec["dt"])
            recs = await asyncio.gather(*(runner.ask(name, model, row, system, names) for row in rows))
            preds = [r["pred"] for r in recs]
            correct = [p is not None and names.index(p) == y for p, y in zip(preds, test.label)]
            tok_in = sum(r["in"] for r in recs)
            tok_out = sum(r["out"] for r in recs)
            res = {
                "accuracy": float(np.mean(correct)),
                "n": len(rows),
                "refusals": sum(bool(r.get("refusal")) for r in recs),
                "errors": sum(1 for r in recs if r.get("error")),
                "usd_per_1k": (tok_in * p_in + tok_out * p_out) / 1e6 / len(rows) * 1000,
                "mean_output_tokens": tok_out / len(rows),
            }
            if lat:
                res["p50_ms"] = float(np.median(lat) * 1000)
                res["p95_ms"] = float(np.percentile(lat, 95) * 1000)
            out.setdefault(name, {})[model] = res
            out_path.write_text(json.dumps(out, indent=2))
            print(f"{name:8s} {model:18s} acc {res['accuracy']:.3f}  refusals {res['refusals']}  errors {res['errors']}  ${res['usd_per_1k']:.3f}/1k" + (f"  p50 {res['p50_ms']:.0f} ms" if lat else ""), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
