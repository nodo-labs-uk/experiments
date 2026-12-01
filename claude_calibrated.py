"""Calibrated Claude baselines on the crowd-labelled datasets, to compare fairly with Clef.

Two variants, for Haiku, Sonnet and Opus at low effort:
- scores + LR: Claude gives a 0-100 score per class; logistic regression is fitted on the scores
  of the smallest training set (100 items, 120 for GoEmotions). For two classes this is a fitted
  threshold, the same help Clef's direct question gets.
- one-shot: the prompt includes one labelled training example per class; the answer is a class name.
Results go to results/claude_cal.json.
"""

import asyncio
import json

import anthropic
import numpy as np
from sklearn.linear_model import LogisticRegression

import more
from claude_zero import MODELS, call, datasets
from common import DATA, RESULTS, load_sample

CACHE = DATA / "claude_cal_cache.jsonl"
CROWD = ("civil", "hatespeech", "argq", "goemotions")


def small_train(name: str):
    if name == "civil":
        return load_sample()[0].groupby("label").head(50)
    trains = next(s for s in more.SPECS if s.name == name).load()[0]
    return trains[min(trains)]


class Runner:
    def __init__(self):
        self.client = anthropic.AsyncAnthropic(max_retries=6)
        self.sem = asyncio.Semaphore(8)
        self.cache = {}
        if CACHE.exists():
            for line in CACHE.open():
                r = json.loads(line)
                self.cache[(r["variant"], r["dataset"], r["model"], r["row"])] = r

    async def ask(self, variant, dataset, model, row, system, schema) -> dict:
        key = (variant, dataset, model, int(row["row"]))
        if key in self.cache:
            return self.cache[key]
        async with self.sem:
            rec = await call(self.client, model, system, row, schema)
        rec.update(variant=variant, dataset=dataset, model=model, row=int(row["row"]))
        self.cache[key] = rec
        with CACHE.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def cost(recs, model) -> float:
    p_in, p_out = MODELS[model]
    return sum(r["in"] * p_in + r["out"] * p_out for r in recs) / 1e6 / len(recs) * 1000


async def main():
    out_path = RESULTS / "claude_cal.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    runner = Runner()
    for name, test, classes, question, subject in datasets():
        if name not in CROWD:
            continue
        train = small_train(name)
        names = list(classes)
        options = "\n".join(f"- {c}: {d}" for c, d in classes.items())
        base = f"You classify {subject}. {question}\n\nOptions:\n{options}"
        score_system = base + "\n\nFor each option, give a score from 0 to 100 for how well the item fits it."
        score_schema = {"type": "object", "properties": {c: {"type": "integer"} for c in names}, "required": names, "additionalProperties": False}
        examples = train.groupby("label").head(1).sort_values("label")
        shots = "\n\n".join(f"Item: {t}\nAnswer: {names[y]}" for t, y in zip(examples.text, examples.label))
        shot_system = base + f"\n\nOne labelled example per option:\n\n{shots}\n\nAnswer with the option name only."
        label_schema = {"type": "object", "properties": {"label": {"type": "string", "enum": names}}, "required": ["label"], "additionalProperties": False}
        tr_rows, te_rows = train.to_dict("records"), test.to_dict("records")
        for model in MODELS:
            def vec(r):
                j = r.get("out_json")
                return [min(max(float(j.get(c, 0)), 0), 100) / 100 for c in names] if isinstance(j, dict) else [0.0] * len(names)

            tr_recs = await asyncio.gather(*(runner.ask("score", name, model, row, score_system, score_schema) for row in tr_rows))
            te_recs = await asyncio.gather(*(runner.ask("score", name, model, row, score_system, score_schema) for row in te_rows))
            Xtr, Xte = np.array([vec(r) for r in tr_recs]), np.array([vec(r) for r in te_recs])
            lr = LogisticRegression(C=1.0, max_iter=5000).fit(Xtr, train.label.values)
            shot_recs = await asyncio.gather(*(runner.ask("one_shot", name, model, row, shot_system, label_schema) for row in te_rows))
            shot_pred = [r["out_json"].get("label") if isinstance(r.get("out_json"), dict) else None for r in shot_recs]
            yte = test.label.values
            res = {
                "scores_lr": float((lr.predict(Xte) == yte).mean()),
                "scores_argmax": float((Xte.argmax(1) == yte).mean()),
                "one_shot": float(np.mean([p is not None and names.index(p) == y for p, y in zip(shot_pred, yte)])),
                "train_size": len(train),
                "refusals": sum(bool(r.get("refusal")) for r in te_recs + shot_recs),
                "usd_per_1k_scores": cost(te_recs, model),
                "usd_per_1k_one_shot": cost(shot_recs, model),
            }
            out.setdefault(name, {})[model] = res
            out_path.write_text(json.dumps(out, indent=2))
            print(f"{name:10s} {model:18s} scores+LR {res['scores_lr']:.3f}  scores argmax {res['scores_argmax']:.3f}  one-shot {res['one_shot']:.3f}  refusals {res['refusals']}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
