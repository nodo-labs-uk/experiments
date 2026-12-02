"""Concept bottleneck loop: Clef-flash answers yes/no questions, logistic regression
predicts the label, and an LLM rewrites the questions from the errors (textual gradients).
Writes results/run.json with the best question set.
"""

import asyncio
import json
import re
import time

import httpx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from common import LLM, RESULTS, TASK, Clef, cf_client, cf_run, load_sample

N_START, MAX_Q, ROUNDS, N_ERRORS, N_DROP = 16, 32, 6, 20, 4


async def llm_list(client: httpx.AsyncClient, prompt: str) -> list[str]:
    result, _ = await cf_run(client, LLM, {"messages": [{"role": "user", "content": prompt}], "max_tokens": 2048, "temperature": 0.7})
    text = result["choices"][0]["message"]["content"]
    m = re.search(r"\[[^\[\]]*\]\s*$", text.strip(), re.S) or re.search(r"\[.*\]", text, re.S)
    items = json.loads(m.group(0)) if m else []
    return [q.strip() for q in items if isinstance(q, str) and q.strip()]


def fit_cv(X: np.ndarray, y: np.ndarray):
    model = LogisticRegression(C=1.0, max_iter=2000)
    pred = cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1]
    model.fit(X, y)
    return model, pred, float(((pred >= 0.5) == y).mean())


def show(text: str, n=300) -> str:
    return text.replace("\n", " ")[:n]


def propose_prompt(train: pd.DataFrame) -> str:
    ex = train.groupby("label").sample(8, random_state=1)
    lines = "\n".join(f"- [{'TOXIC' if l else 'NOT TOXIC'}] {show(t)}" for t, l in zip(ex.text, ex.label))
    return f"""Task: {TASK}

The non-toxic examples are borderline: some raters flagged them, but most did not.

Examples:
{lines}

Write {N_START} yes/no questions about a comment. A small model will answer each question
with a probability, and a linear classifier will combine the answers. Good questions are
concrete, observable features (tone, targets, specific language), not the label itself.
Each question must stand alone and be answerable from the comment text.

Reply with only a JSON array of {N_START} question strings."""


def revise_prompt(questions, weights, errors: pd.DataFrame, n_new: int) -> str:
    qlines = "\n".join(f"{i + 1}. (weight {w:+.2f}) {q}" for i, (q, w) in enumerate(zip(questions, weights)))
    elines = "\n".join(
        f"- [true: {'TOXIC' if l else 'NOT TOXIC'}, predicted P(toxic)={p:.2f}] {show(t)}"
        for t, l, p in zip(errors.text, errors.label, errors.pred)
    )
    total = N_DROP + n_new
    return f"""Task: {TASK}

A linear classifier combines a small model's yes/no answers to these questions.
Weights near zero mean the question adds little.

Current questions:
{qlines}

Comments the classifier got wrong:
{elines}

Explain to yourself briefly what the misclassified comments have in common that the current
questions miss. Then write {total} new yes/no questions that would separate these errors.
They will replace the {N_DROP} weakest questions and add {n_new} more. Each must be a concrete,
observable feature, answerable from the comment text alone, and different from the questions above.

End your reply with a JSON array of exactly {total} question strings."""


async def main():
    RESULTS.mkdir(exist_ok=True)
    train, test = load_sample()
    ytr, yte = train.label.values, test.label.values
    log = []
    t_start = time.perf_counter()
    async with cf_client() as client:
        clef = Clef(client)
        questions = (await llm_list(client, propose_prompt(train)))[:N_START]
        best = None
        for rnd in range(ROUNDS + 1):
            Xtr = await clef.score(train, questions)
            model, pred, cv_acc = fit_cv(Xtr, ytr)
            accepted = best is None or cv_acc > best["cv_acc"]
            # Test is reported for observation only; it never decides what is kept.
            Xte = await clef.score(test, questions)
            test_acc = float((model.predict(Xte) == yte).mean())
            print(f"round {rnd}: {len(questions)} questions  train-CV {cv_acc:.3f}  test {test_acc:.3f}  {'kept' if accepted else 'rejected'}", flush=True)
            log.append({"round": rnd, "questions": questions, "cv_acc": cv_acc, "test_acc": test_acc, "accepted": accepted})
            if accepted:
                best = {"questions": questions, "cv_acc": cv_acc, "test_acc": test_acc, "weights": model.coef_[0], "pred": pred}
            if rnd == ROUNDS:
                break

            # Textual gradient step from the best set so far.
            qs, w = best["questions"], best["weights"]
            tr = train.assign(pred=best["pred"])
            errors = tr[(tr.pred >= 0.5) != tr.label].assign(margin=lambda d: (d.pred - 0.5).abs())
            errors = errors.sort_values("margin", ascending=False).head(N_ERRORS)
            n_new = min(4, MAX_Q - len(qs))
            weakest = set(np.argsort(np.abs(w))[:N_DROP])
            new = await llm_list(client, revise_prompt(qs, w, errors, n_new))
            kept = [q for i, q in enumerate(qs) if i not in weakest]
            questions = kept + [q for q in new if q not in kept][: N_DROP + n_new]

    final = sorted(zip(best["questions"], best["weights"]), key=lambda t: -abs(t[1]))
    print(f"\nbest: train-CV {best['cv_acc']:.3f}  test {best['test_acc']:.3f}  ({time.perf_counter() - t_start:.0f}s, {clef.tokens} Clef tokens)")
    for q, w in final:
        print(f"  {w:+.2f}  {q}")
    out = {
        "rounds": log,
        "loop_seconds": time.perf_counter() - t_start,
        "clef_tokens": clef.tokens,
        "best": {"cv_acc": best["cv_acc"], "test_acc": best["test_acc"], "questions": [{"q": q, "w": float(w)} for q, w in final]},
    }
    (RESULTS / "run.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
