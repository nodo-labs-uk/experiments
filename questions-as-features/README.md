# Questions as features

Code and results for the Nodo Labs post [Dense interpretable embeddings from decision models](https://nodolabs.co.uk/blog/cloudflare-decision-models).

We build embeddings from a decision model's answers to yes/no questions, and test them for search, vector arithmetic and classification. For classification:

1. An LLM writes about 20 yes/no questions for a task, such as "does the comment use profanity?".
2. Cloudflare's [Clef-flash](https://blog.cloudflare.com/clef-decision-models/) answers them for each item and returns a probability for each one.
3. The probabilities are the item's embedding. Logistic regression learns from labelled examples how much each answer counts.

We compare this with Clef-flash asked the task question directly, standard embeddings (BGE-M3 and EmbeddingGemma-2, plus OpenAI text-embedding-3-large on the text datasets) with logistic regression, TF-IDF or colour histograms with logistic regression, Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5, and OpenAI gpt-6-luna and gpt-6.2-sol, on nine public datasets.

For search (`rag.py`), Claude Opus 5.5 writes 512 topic questions for SciFact, Clef-flash answers them for every abstract and claim, and abstracts are ranked by cosine similarity. For arithmetic (`analogies.py`), Claude Opus 5.5 writes 64 questions about places, Clef-flash answers them for 93 names, and we solve analogies such as France:Paris :: Japan:? with Paris - France + Japan.

## Search results

SciFact test set (300 claims, 5,183 abstracts). nDCG@10 / recall@100 in %. OpenAI is cut to its first dimensions and BGE-M3 to its first principal components.

| Dimensions | Questions | BGE-M3 | OpenAI text-embedding-3-large |
|---|---|---|---|
| 64 | 22.1 / 63.1 | 51.6 / 85.8 | 55.1 / 83.8 |
| 128 | 33.0 / 76.5 | 59.0 / 88.9 | 67.8 / 93.8 |
| 256 | 48.0 / 91.2 | 63.6 / 90.5 | 73.3 / 96.2 |
| 512 | 54.9 / 94.3 | 64.4 / 90.8 | 74.6 / 97.0 |
| Full (1,024 / 3,072) | | 65.4 / 90.7 | 77.1 / 97.7 |

`results/rag.json` also has 16 and 32 dimensions and the questions standardised over the abstracts. `results/rag_examples.json` lists, for five hits and five misses, the questions that add the most to each match.

## Arithmetic results

Share of 132 analogies solved in each set (12 pairs).

| Set | Questions (64) | Questions without the 11 that name a country | BGE-M3 | OpenAI |
|---|---|---|---|---|
| Country to capital | 95.5 | 90.9 | 87.1 | 87.1 |
| Country to dish | 82.6 | 69.7 | 40.9 | 78.0 |

`results/analogies.json` also has four sums such as New York - the United States + rain + fish and chips, with the nearest cities for each embedding and for setting the question embedding's answers by hand.

## Classification results

Test accuracy in %. Cells list the training sizes from smallest to largest.

| Dataset (training sizes) | Clef zero-shot | Clef questions + LR | Questions + direct answer + LR | Embeddings + LR | TF-IDF or colour + LR | Best Claude zero-shot |
|---|---|---|---|---|---|---|
| Civil Comments (100/400/1600/6400) | 80.0 | 80.6 / 82.6 / 82.8 / 82.8 | 80.8 / 82.4 / 83.2 / 82.8 | 60.4 / 64.2 / 69.0 / 71.0 | 51.8 / 59.0 / 62.2 / 66.2 | 68.4 (Opus) |
| EuroSAT (100/400/1600) | 61.4 | 83.8 / 85.4 / 89.0 | 86.4 / 88.6 / 90.2 | 82.8 / 87.6 / 91.4 | 43.4 / 50.4 / 59.0 | 52.4 (Haiku) |
| Amazon polarity (100/400/1600) | 97.6 | 97.0 / 97.8 / 97.8 | 97.4 / 97.6 / 97.6 | 93.6 / 93.8 / 94.0 | 76.8 / 80.2 / 86.2 | 98.2 (Sonnet) |
| Banking77, 10 card intents (100/300/600) | 96.2 | 94.5 / 94.2 / 94.2 | 96.2 / 96.2 / 96.0 | 90.2 / 92.8 / 92.0 | 69.8 / 85.8 / 90.2 | 94.5 (Opus) |
| Fashion-MNIST (100/400/1600) | 77.6 | 82.0 / 84.4 / 84.4 | 83.2 / 85.2 / 86.0 | 72.4 / 78.6 / 81.4 | 24.8 / 31.2 / 33.4 | 78.2 (Sonnet) |
| Beans (90/360/900) | 70.9 | 96.2 / 96.6 / 96.6 | 93.5 / 95.4 / 95.4 | 86.6 / 91.2 / 92.3 | 58.6 / 65.9 / 67.8 | 75.9 (Haiku) |
| GoEmotions, 6 negative emotions (120/480/1800) | 65.0 | 53.3 / 58.1 / 60.2 | 63.7 / 65.6 / 65.8 | 51.2 / 52.5 / 57.1 | 31.7 / 40.8 / 49.6 | 50.6 (Sonnet) |
| Measuring Hate Speech (100/400/1600) | 60.4 | 66.6 / 70.0 / 72.4 | 69.4 / 70.8 / 72.4 | 61.4 / 63.0 / 67.4 | 55.4 / 61.4 / 64.4 | 66.0 (Sonnet) |
| IBM Argument Quality (100/400/1600) | 61.4 | 63.6 / 61.8 / 63.4 | 63.6 / 63.6 / 64.6 | 49.4 / 60.0 / 64.8 | 54.8 / 51.0 / 57.8 | 70.8 (Opus) |

OpenAI text-embedding-3-large + LR on the six text datasets is in `results/openai.json`. With the smallest training set it is below the best Clef-flash classifier on all six; with the largest it passes it on hate speech (76.6 against 72.4) and argument quality (66.2 against 64.6), and stays 9 points behind on Civil Comments (74.0 against 82.8).

OpenAI gpt-6-luna and gpt-6.2-sol zero-shot are in `results/openai_zero.json`. gpt-6.2-sol scored 75.4 on EuroSAT, 76.0 on Fashion-MNIST and 88.1 on Beans; on text both were close to Claude. `results/many_shot.json` has LLMs given the smallest training set (100 examples, 120 for GoEmotions) in the prompt: Haiku on the six text datasets, and gpt-6-luna on Civil Comments only. The examples moved Haiku by 3.2 points at most. The OpenAI credit ran out before the rest of the GPT many-shot runs; the gpt-6.2-sol many-shot calls also missed the prompt cache, which made them expensive.

The calibrated Claude results (a classifier fitted to 0-100 scores, and one example per class) are in `results/claude_cal.json`. `uv run python summary.py` prints this table from the results files and caches.

Read the results with these caveats in mind:

- Each dataset has one fixed test set of 260 to 500 items. Differences under about 4 points can be noise (about 5 on Beans).
- The fair control for "do the extra questions help?" is Clef-flash's direct answer fed to logistic regression ("Clef-flash choice probabilities + LR" in the results files), not zero-shot.
- In Civil Comments, every negative example is borderline: 10% to 50% of raters flagged it. Clearly polite comments are left out.
- We chose the three extra crowd-labelled datasets (hate speech, argument quality, emotions) after the Civil Comments result, to see whether it held.

## Running it

You need Python 3.15 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python download_data.py   # about 460 MB of public datasets into data/
```

The Clef and Claude answers are cached in `data/*_cache.jsonl` (the SciFact one is gzipped, because it is over GitHub's file limit), so every script reruns from the cache without calling Clef or Claude. The scripts still need the Workers AI keys set. Only the embeddings are not included: the scripts fetch them again from Workers AI, which costs a few cents.

To call the APIs, set these in the environment or in a `.env` file:

```
CLOUDFLARE_ACCOUNT_ID=...
CLOUDFLARE_AI_TOKEN=...   # a Workers AI token with Read and Edit permission
ANTHROPIC_API_KEY=...     # only for the Claude baselines and for writing new search or arithmetic questions
OPENAI_API_KEY=...        # only for openai_embed.py, openai_zero.py, many_shot.py, rag.py and analogies.py
```

Run the scripts in this order:

| Script | What it does | Writes |
|---|---|---|
| `cbm.py` | Writes and rewrites the Civil Comments questions, keeping a change only if cross-validated training accuracy improves | `results/run.json` |
| `compare.py` | Civil Comments baselines, latency and cost | `results/compare.json` |
| `curve.py` | Civil Comments learning curve, 100 to 6,400 training comments | `results/curve.json` |
| `eurosat.py` | EuroSAT | `results/eurosat.json` |
| `more.py` | The other seven datasets (pass names to run only some) | `results/more.json` |
| `claude_zero.py` | Claude zero-shot on all nine test sets | `results/claude.json` |
| `claude_calibrated.py` | Claude with a fitted classifier and one-shot, on the four crowd-labelled sets | `results/claude_cal.json` |
| `openai_embed.py` | OpenAI text-embedding-3-large + LR on the six text datasets | `results/openai.json` |
| `openai_zero.py` | OpenAI gpt-6-luna and gpt-6.2-sol zero-shot on all nine test sets | `results/openai_zero.json` |
| `many_shot.py` | Haiku and GPT with the smallest training set in the prompt, text datasets | `results/many_shot.json` |
| `question_count.py` | Accuracy with 1 to 16 questions (chosen on training data, or random) and with pretrained embeddings cut to their first principal components; runs from the caches | `results/question_count.json` |
| `penalty.py` | Logistic regression on the questions and the full embeddings with no penalty, fixed strengths and a cross-validated strength; runs from the caches, slowly | `results/penalty.json`; partial run in `results/penalty_partial.txt` |
| `summary.py` | Prints the classification table above | |
| `rag.py` | Search on SciFact with question embeddings, BGE-M3 and OpenAI, at 16 to 512 dimensions, and the questions behind example matches | `results/rag.json`, `results/rag_examples.json` |
| `analogies.py` | Analogies and vector sums with question embeddings, BGE-M3 and OpenAI | `results/analogies.json` |
| `viz_embeddings.py`, `gif_data.py`, `make_gif.py`, `gif_embedding_data.py`, `make_gif_embeddings.py`, `example_images.py`, `examples.py` | Data and figures for the blog post: `make_gif.py` draws the classification animation, `make_gif_embeddings.py` the search and arithmetic ones | `results/gif_data.json`, `results/gif_search.json`, `results/gif_arith.json` |

`common.py` holds the data loading, the Workers AI and Claude clients, and the caches. `logs/` has the console output from our runs.

Running everything from scratch, without the caches, cost us about $13 of Workers AI usage ($11 of it for the 512 SciFact questions) and about $30 of Claude usage, most of it for Opus.

## Datasets

| Dataset | Licence | Paper |
|---|---|---|
| [Civil Comments](https://huggingface.co/datasets/google/civil_comments) | CC0 | [Borkan et al., 2019](https://arxiv.org/abs/1903.04561) |
| [Measuring Hate Speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) | CC BY 4.0 | [Kennedy et al., 2020](https://arxiv.org/abs/2009.10277) |
| [IBM Argument Quality 30k](https://huggingface.co/datasets/ibm-research/argument_quality_ranking_30k) | CC BY 3.0 | [Gretz et al., 2020](https://arxiv.org/abs/1911.11408) |
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) | Apache 2.0 | [Demszky et al., 2020](https://arxiv.org/abs/2005.00547) |
| [Amazon polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) | Apache 2.0 | [Zhang et al., 2015](https://arxiv.org/abs/1509.01626) |
| [Banking77](https://huggingface.co/datasets/PolyAI/banking77) | CC BY 4.0 | [Casanueva et al., 2020](https://arxiv.org/abs/2003.04807) |
| [EuroSAT RGB](https://huggingface.co/datasets/timm/eurosat-rgb) | MIT | [Helber et al., 2019](https://arxiv.org/abs/1709.00029) |
| [Fashion-MNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist) | MIT | [Xiao et al., 2017](https://arxiv.org/abs/1708.07747) |
| [Beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans) | MIT | [Makerere AI Lab](https://github.com/AI-Lab-Makerere/ibean) |
| [SciFact](https://huggingface.co/datasets/BeIR/scifact) (BEIR version) | CC BY-NC 2.0 | [Wadden et al., 2020](https://arxiv.org/abs/2004.14974) |

## Background

The method is a concept bottleneck ([Koh et al., 2020](https://arxiv.org/abs/2007.04612)). [Ludan et al., 2023](https://arxiv.org/abs/2310.19660) applied it to text with GPT-4 answering the questions. A decision model like Clef makes each answer cheap and fast.

## How this was made

Claude (Anthropic's model, working in Claude Code) wrote and ran this code. The Nodo Labs team chose what to test and reviewed the results. A second Claude agent reviewed the code for data leakage and checked the numbers against the results files.

## Licence

The code is MIT-licensed (see [`LICENSE`](../LICENSE) at the top of the repository). The datasets keep their own licences, listed above.
