"""Retrieval with question embeddings, compared with BGE-M3 and OpenAI text-embedding-3-large.

Data: SciFact from BEIR (5,183 abstracts, 300 test claims with relevance labels), CC BY-NC 2.0.
Download it into data/ with download_data.py.

Claude Opus 5.5 writes 512 yes/no questions that tell the abstracts apart, in two rounds of 256. Clef-flash answers every question
for every abstract and every claim, and the answer probabilities are the embedding. Each claim's
nearest abstracts are ranked by cosine similarity, and we report nDCG@10 and recall@100.

Needs CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_AI_TOKEN and OPENAI_API_KEY for the first run. Answers
and embeddings are cached in data/, so later runs make no calls. Results go to results/rag.json.
"""

import asyncio
import json
import os
import re

import anthropic
import httpx
import numpy as np
import pandas as pd

from common import DATA, RESULTS, Clef, cf_client, embed_all
from openai_embed import embed_texts

N_QUESTIONS = 512
ROUND = 256
WRITER = "claude-opus-5-5"
SIZES = [16, 32, 64, 128, 256, 512]


def load_scifact():
    corpus = pd.read_parquet(DATA / "scifact_corpus.parquet")
    corpus["text"] = (corpus.title.str.strip() + ". " + corpus.text.str.strip()).str.strip(". ")
    queries = pd.read_parquet(DATA / "scifact_queries.parquet")
    qrels = pd.read_csv(DATA / "scifact_qrels_test.tsv", sep="\t", dtype=str)
    queries = queries[queries._id.isin(qrels["query-id"])].reset_index(drop=True)
    # Integer row ids for the caches: abstracts keep their ids, claims are offset so they never clash.
    corpus["row"] = corpus._id.astype(int)
    queries["row"] = 10**9 + queries._id.astype(int)
    relevant = qrels.groupby("query-id")["corpus-id"].apply(set).to_dict()
    return corpus, queries, relevant


async def get_questions(corpus: pd.DataFrame) -> list[str]:
    """Questions written in rounds of ROUND. Each round sees a different sample of titles and the
    questions so far. The list is saved after each round, so raising N_QUESTIONS only adds rounds."""
    path = RESULTS / "scifact_questions.json"
    questions = json.loads(path.read_text()) if path.exists() else []
    while len(questions) < N_QUESTIONS:
        titles = "\n".join(f"- {t}" for t in corpus.title.sample(400, random_state=len(questions) // ROUND))
        so_far = ""
        if questions:
            listed = "\n".join(f"- {q}" for q in questions)
            so_far = f"\nWe already have these questions, so do not repeat their topics:\n{listed}\n"
        prompt = f"""A small model will read scientific abstracts, and short scientific claims, and answer
yes/no questions about each with a probability. The answers form a vector, and we will find the
abstracts that support or refute a claim by comparing vectors. So the questions must tell the
abstracts apart by topic: the disease, organ or tissue, organism, gene or molecule, intervention,
method and kind of study.

Here is a random sample of 400 of the 5,183 abstract titles:
{titles}
{so_far}
Write {ROUND} {"new " if questions else ""}yes/no questions. Ask about concrete topics, such as "Is it about cancer?",
"Does it study mice?" or "Is insulin involved?", not about the abstract's wording. Mix broad
questions (true for about a fifth of abstracts) with narrow ones (true for one or two percent),
cover the whole sample, and do not repeat a topic. Each question must make sense for a
one-sentence claim as well as for an abstract.

Reply with only a JSON array of {ROUND} question strings."""
        async with anthropic.AsyncAnthropic().messages.stream(
            model=WRITER, max_tokens=32000, messages=[{"role": "user", "content": prompt}]
        ) as stream:
            r = await stream.get_final_message()
        text = "".join(b.text for b in r.content if b.type == "text")
        new = [q.strip() for q in json.loads(re.search(r"\[.*\]", text, re.S).group(0))]
        questions = list(dict.fromkeys(questions + new))[: len(questions) + ROUND]
        path.write_text(json.dumps(questions, indent=2))
    return questions[:N_QUESTIONS]


def unit(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def evaluate(D: np.ndarray, Q: np.ndarray, corpus, queries, relevant) -> dict:
    """nDCG@10 and recall@100 for cosine ranking. SciFact's labels are all 1, so gains are binary."""
    S = unit(Q) @ unit(D).T
    ids = corpus._id.to_numpy()
    ndcg, rec = [], []
    discount = 1 / np.log2(np.arange(2, 12))
    for i, qid in enumerate(queries._id):
        rel = relevant[qid]
        top = ids[np.argsort(-S[i])[:100]]
        gains = np.array([d in rel for d in top[:10]], dtype=float)
        ideal = discount[: min(len(rel), 10)].sum()
        ndcg.append((gains * discount).sum() / ideal)
        rec.append(len(rel & set(top)) / len(rel))
    return {"ndcg@10": round(100 * float(np.mean(ndcg)), 1), "recall@100": round(100 * float(np.mean(rec)), 1)}


def standardise(D: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and scale each question by its mean and spread over the abstracts."""
    mu, sd = D.mean(0), D.std(0) + 1e-6
    return (D - mu) / sd, (Q - mu) / sd


def pca(D: np.ndarray, Q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mu = D.mean(0)
    _, _, Vt = np.linalg.svd(D - mu, full_matrices=False)
    return (D - mu) @ Vt[:k].T, (Q - mu) @ Vt[:k].T


def explain(D: np.ndarray, Q: np.ndarray, questions: list[str], corpus, queries, relevant, n=5) -> dict:
    """For the first n claims whose top abstract is right, and the first n whose top abstract is
    wrong, list the questions that add most to the cosine similarity, with both answers."""
    S = unit(Q) @ unit(D).T
    out: dict = {"hits": [], "misses": []}
    for i, qid in enumerate(queries._id):
        j = int(S[i].argmax())
        kind = "hits" if corpus._id.iloc[j] in relevant[qid] else "misses"
        if len(out[kind]) >= n:
            continue
        share = Q[i] * D[j] / (np.linalg.norm(Q[i]) * np.linalg.norm(D[j]))
        out[kind].append({
            "claim": queries.text.iloc[i], "top abstract": corpus.title.iloc[j], "similarity": round(float(S[i, j]), 3),
            "questions": [{"question": questions[t], "claim": round(float(Q[i, t]), 2), "abstract": round(float(D[j, t]), 2)}
                          for t in np.argsort(-share)[:5]],
        })
    return out


async def main():
    corpus, queries, relevant = load_scifact()
    async with cf_client() as client:
        questions = await get_questions(corpus)
        clef = Clef(client, dataset="scifact_")
        Dq = await clef.score(corpus, questions)
        Qq = await clef.score(queries, questions)
        print(f"  clef-flash tokens this run: {clef.tokens:,}")
        Db = await embed_all(client, corpus, cache="scifact_bge_m3", batch=16)
        Qb = await embed_all(client, queries, cache="scifact_bge_m3")
    usage: dict = {}
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}, timeout=120) as oa:
        Do = await embed_texts(oa, corpus, "scifact_openai", usage)
        Qo = await embed_texts(oa, queries, "scifact_openai", usage)
    print(f"  openai tokens this run: {usage.get('tokens', 0):,}")

    res: dict = {"questions": {}, "questions standardised": {}, "BGE-M3": {}, "OpenAI": {}}
    for k in SIZES:
        res["questions"][k] = evaluate(Dq[:, :k], Qq[:, :k], corpus, queries, relevant)
        res["questions standardised"][k] = evaluate(*standardise(Dq[:, :k], Qq[:, :k]), corpus, queries, relevant)
        # Same number of dimensions: OpenAI's first k dimensions (the API's own shortening) and BGE-M3's top k principal components.
        res["OpenAI"][k] = evaluate(Do[:, :k], Qo[:, :k], corpus, queries, relevant)
        res["BGE-M3"][k] = evaluate(*pca(Db, Qb, k), corpus, queries, relevant)
    res["OpenAI"]["full (3072)"] = evaluate(Do, Qo, corpus, queries, relevant)
    res["BGE-M3"]["full (1024)"] = evaluate(Db, Qb, corpus, queries, relevant)
    for name, r in res.items():
        print(name, r)
    (RESULTS / "rag.json").write_text(json.dumps(res, indent=2))
    examples = explain(Dq, Qq, questions, corpus, queries, relevant)
    (RESULTS / "rag_examples.json").write_text(json.dumps(examples, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
