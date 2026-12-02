"""Many-shot LLMs: the same ~100 labelled training examples the classifiers learn from, in the prompt.

The classifiers in curve.py and more.py learn from about 100 labelled examples, and the zero-shot
LLMs see none. Here Haiku, gpt-6-luna and gpt-6.2-sol get that same smallest training set as
examples in the system prompt, in a fixed shuffled order, and answer each test item with one class
name. Text datasets only. The examples are a shared prefix, so prompt caching makes most input
tokens cheap. Results go to results/many_shot.json.

Known problem: gpt-6.2-sol caches only up to a breakpoint, which by default is the end of the
last message (the test item), so the gpt-6.2-sol calls here never read the cache. Our OpenAI credit
ran out partway, and only Haiku (all six) and gpt-6-luna (civil) finished.
"""

import asyncio
import json

import anthropic

import more
import openai_zero
from claude_zero import call as claude_call
from claude_zero import datasets
from common import DATA, RESULTS
from curve import load_curve

TEXT = ("civil", "amazon", "banking", "goemotions", "hatespeech", "argq")
CLAUDE = {"claude-haiku-5-5": (0.10, 0.01, 0.125, 0.50)}  # USD per million: input, cache read, cache write, output
BUDGET = 8.0  # USD; stop if the run spends more than this


def small_train(name: str):
    if name == "civil":
        return load_curve()[0][100]
    trains = next(s for s in more.SPECS if s.name == name).load()[0]
    return trains[min(trains)]


def claude_usd(rec: dict, model: str) -> float:
    p_in, p_read, p_write, p_out = CLAUDE[model]
    return (rec["in"] * p_in + rec.get("cache_read", 0) * p_read + rec.get("cache_write", 0) * p_write + rec["out"] * p_out) / 1e6


class ClaudeRunner:
    path = DATA / "many_shot_claude_cache.jsonl"

    def __init__(self):
        self.client = anthropic.AsyncAnthropic(max_retries=6)
        self.sem = asyncio.Semaphore(32)
        self.cache = {}
        if self.path.exists():
            for line in self.path.open():
                r = json.loads(line)
                self.cache[(r["dataset"], r["model"], r["row"])] = r

    async def ask(self, dataset, model, row, system, names, cache_key=None) -> dict:
        key = (dataset, model, int(row["row"]))
        if key in self.cache:
            return self.cache[key]
        schema = {"type": "object", "properties": {"label": {"type": "string", "enum": names}}, "required": ["label"], "additionalProperties": False}
        blocks = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        async with self.sem:
            rec = await claude_call(self.client, model, blocks, row, schema)
        parsed = rec.pop("out_json")
        rec["pred"] = parsed.get("label") if isinstance(parsed, dict) else None
        rec.update(dataset=dataset, model=model, row=int(row["row"]))
        if not rec.get("error"):
            self.cache[key] = rec
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec


async def main():
    out_path = RESULTS / "many_shot.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    claude = ClaudeRunner()
    oai = openai_zero.Runner(DATA / "many_shot_openai_cache.jsonl")
    runners = {m: (claude, lambda r, m=m: claude_usd(r, m)) for m in CLAUDE}
    runners |= {m: (oai, lambda r, m=m: openai_zero.usd(r, m)) for m in openai_zero.MODELS}
    spent = 0.0
    for name, test, classes, question, subject in datasets():
        if name not in TEXT:
            continue
        names = list(classes)
        train = small_train(name).sample(frac=1, random_state=0)
        options = "\n".join(f"- {c}: {d}" for c, d in classes.items())
        shots = "\n\n".join(f"Item: {t}\nAnswer: {names[y]}" for t, y in zip(train.text, train.label))
        system = (f"You classify {subject}. {question}\n\nOptions:\n{options}\n\n"
                  f"Here are {len(train)} labelled examples:\n\n{shots}\n\nAnswer with the option name only.")
        rows = test.to_dict("records")
        for model, (runner, usd) in runners.items():
            if spent > BUDGET:
                print(f"stopping: spent ${spent:.2f}, over the ${BUDGET} budget")
                return
            ask = lambda row: runner.ask(name, model, row, system, names, f"{name}-many-shot")
            first = [await ask(rows[0])]  # writes the cache before the parallel calls read it
            recs = first + list(await asyncio.gather(*(ask(row) for row in rows[1:])))
            correct = [r["pred"] is not None and names.index(r["pred"]) == y for r, y in zip(recs, test.label)]
            cost = sum(usd(r) for r in recs)
            spent += cost
            res = {"accuracy": sum(correct) / len(recs), "n": len(recs), "shots": len(train),
                   "errors": sum(1 for r in recs if r.get("error")), "usd": cost}
            out.setdefault(name, {})[model] = res
            out_path.write_text(json.dumps(out, indent=2))
            print(f"{name:10s} {model:18s} acc {res['accuracy']:.3f}  errors {res['errors']}  ${cost:.2f}  (total ${spent:.2f})", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
