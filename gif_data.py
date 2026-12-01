"""Real numbers for the pipeline animation: one Civil Comments test item through each method."""

import asyncio
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import DATA, DIRECT_Q, RESULTS, Clef, embed_all, load_sample

TEXT_START = "damn that is spot on"


async def main():
    train, test = load_sample()
    item = test[test.text.str.startswith(TEXT_START)]
    questions = [q["q"] for q in json.loads((RESULTS / "run.json").read_text())["best"]["questions"]]
    clef = Clef(None)
    Q = await clef.score(item, questions)
    Qtr = await clef.score(train, questions)
    q_lr = LogisticRegression(max_iter=2000).fit(Qtr, train.label)
    E = await embed_all(None, item)
    Etr = await embed_all(None, train)
    e_lr = LogisticRegression(max_iter=2000).fit(Etr, train.label)
    direct = (await clef.score(item, [DIRECT_Q]))[0, 0]
    opus = next(json.loads(l)["pred"] for l in open(DATA / "claude_cache.jsonl")
                if '"civil"' in l and '"claude-opus-5-5"' in l and json.loads(l)["row"] == int(item.row.iloc[0]))
    out = {
        "text": item.text.iloc[0],
        "label": "toxic" if item.label.iloc[0] else "not toxic",
        "questions": [{"q": q, "p": round(float(p), 2)} for q, p in zip(questions, Q[0])],
        "questions_lr_p_toxic": round(float(q_lr.predict_proba(Q)[0, 1]), 2),
        "embedding_first": [round(float(v), 3) for v in E[0, :40]],
        "embedding_dims": int(E.shape[1]),
        "embedding_lr_p_toxic": round(float(e_lr.predict_proba(E)[0, 1]), 2),
        "clef_direct_p": round(float(direct), 2),
        "opus": opus,
    }
    (RESULTS / "gif_data.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "embedding_first"}, indent=1))


asyncio.run(main())
