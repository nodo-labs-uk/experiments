"""Data for the search and arithmetic animations. Runs from the caches.

results/gif_search.json: one SciFact claim through the decision model embedding and OpenAI's
embedding, and the abstract each puts first.
results/gif_arith.json: Paris - France + Japan on eight of the 64 place questions, and the
nearest cities."""

import asyncio
import json

import numpy as np

from common import DATA, RESULTS, Clef
import analogies
from rag import load_scifact, unit

# Questions shown in the arithmetic animation, by the words that pick them out.
ARITH_ROWS = ["Europe", "France", "French language", "wine", "Asia", "Japan", "rice", "big cities"]
CLAIM_ID = "53"  # "ALDH1 expression is associated with poorer prognosis in breast cancer."


def arithmetic():
    names = analogies.items()
    questions = asyncio.run(analogies.get_questions())
    X = asyncio.run(Clef(None, dataset="analogy_").score(analogies.frame(names), questions))
    idx = {n: i for i, n in enumerate(names)}
    v = X[idx["Paris"]] - X[idx["France"]] + X[idx["Japan"]]
    cities = set(analogies.CAPITALS.values()) | set(analogies.OTHER_CITIES)
    nearest = analogies.nearest(v, X, names, {"Paris", "France", "Japan"}, cities)
    rows = []
    for word in ARITH_ROWS:
        j = analogies.find(questions, word)
        rows.append({"q": questions[j], **{n: round(float(X[idx[n]][j]), 2) for n in ["Paris", "France", "Japan", nearest[0]]},
                     "result": round(float(v[j]), 2)})
    out = {"nearest": nearest, "rows": rows}
    (RESULTS / "gif_arith.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def search():
    corpus, queries, relevant = load_scifact()
    questions = json.loads((RESULTS / "scifact_questions.json").read_text())
    clef = Clef(None, dataset="scifact_")
    D = asyncio.run(clef.score(corpus, questions))
    Q = asyncio.run(clef.score(queries, questions))
    stored = np.load(DATA / "scifact_openai.npz")
    Do = np.stack([stored[str(r)] for r in corpus.row])
    Qo = np.stack([stored[str(r)] for r in queries.row])

    i = int(np.where(queries._id == CLAIM_ID)[0][0])
    rel = relevant[CLAIM_ID]

    def first(A, B):
        s = unit(B[i : i + 1]) @ unit(A).T
        j = int(s[0].argmax())
        return j, {"title": corpus.title.iloc[j], "similarity": round(float(s[0, j]), 2), "relevant": corpus._id.iloc[j] in rel}

    jq, top_q = first(D, Q)
    _, top_o = first(Do, Qo)
    share = Q[i] * D[jq] / (np.linalg.norm(Q[i]) * np.linalg.norm(D[jq]))
    out = {
        "claim": queries.text.iloc[i],
        "answers": [{"q": questions[t], "p": round(float(Q[i, t]), 2)} for t in np.argsort(-Q[i])[:6]],
        "n_questions": len(questions),
        "questions_top": top_q,
        "why": [{"q": questions[t], "claim": round(float(Q[i, t]), 2), "abstract": round(float(D[jq, t]), 2)} for t in np.argsort(-share)[:3]],
        "openai_first": [round(float(x), 3) for x in Qo[i, :24]],
        "openai_dims": int(Qo.shape[1]),
        "openai_top": top_o,
    }
    (RESULTS / "gif_search.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    search()
    arithmetic()
