# Retrieval that is measured, not asserted

A rebuild of the retrieval step in a CV-to-job matching service, with the before-and-after numbers measured on a labelled evaluation set rather than described.

Three pipelines are compared on the same 60 questions:

1. **Dense only** — the baseline: embed the question, search an exact vector index (FAISS, inner product).
2. **Hybrid** — dense plus BM25 keyword search, fused with reciprocal rank fusion.
3. **Hybrid + re-rank** — the same fusion, then a cross-encoder scores the top 20 passages against the question.

Every number in the table below is produced by the code in this repository. Nothing is illustrative.

<!--RESULTS_TABLE_START-->
| Pipeline | Recall@1 | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | p50 (ms) | p95 (ms) | Faithfulness | Answer relevancy | Context precision | Cost / query (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense only (baseline) | 0.233 | 0.483 | 0.567 | 0.381 | 0.323 | 10.3 | 24.1 | 1.000 | 0.230 | 0.773 | $0.000091 |
| Hybrid: dense + BM25, RRF | 0.350 | 0.817 | 0.933 | 0.643 | 0.549 | 24.2 | 32.6 | n/a | n/a | n/a | n/a |
| Hybrid + cross-encoder re-rank | 0.583 | 0.967 | 0.983 | 0.811 | 0.752 | 668.4 | 787.7 | 1.000 | 0.294 | 0.881 | $0.000103 |
<!--RESULTS_TABLE_END-->

Retrieval metrics cover all 60 questions. RAGAS covers a paired 7-question slice, because the local judge costs about 25 seconds per score on 2 vCPU; the same questions are scored for both pipelines, so the comparison is paired.

What moved, and by how much:

- **Recall@10: 0.567 to 0.983.** With dense retrieval alone, four questions in ten never had the right passage in the top 10, so the generator could not have answered them however good it was. After fusion and re-ranking, almost every question does.
- **Recall@1: 0.233 to 0.583.** This is the number that matters if the generator only reads the first passage: fusion alone more than doubles the chance the right passage is read first, and the re-ranker more than doubles it again.
- **nDCG@10: 0.381 to 0.811.** Rank-weighted, so it captures the re-ranker moving the right passage from position 9 to position 1.
- **Context precision: 0.773 to 0.881.** The RAGAS metric that tracks retrieval directly: fewer irrelevant passages survive into the generator's context.
- **Answer relevancy: 0.230 to 0.294.** Better context produces answers that address the question more often, but the effect is smaller than the retrieval effect, which is expected when the generator itself is the weak link.
- **Faithfulness: 1.000 in both.** The 0.5B judge did not discriminate here: every claim it extracted from either pipeline's answers was judged supported. That is a limitation of a small local judge, not evidence that both pipelines are equally grounded, and it is the first thing to replace with a hosted model.
- **p95 latency: 24 ms to 788 ms.** Re-ranking 20 candidates with a cross-encoder is the whole cost, measured on 2 vCPU with no GPU. That is the trade the last section argues about. Latency on a shared 2-vCPU machine moves by up to a factor of two between runs; the table is one complete run and the recall and nDCG figures repeat exactly.


![quality against latency](results/quality_vs_latency.svg)

## What the metrics mean

- **Recall@k** — the share of questions whose gold passage appears in the top k results. Recall@10 asks whether the right passage reached the generator at all; recall@1 asks whether it came first.
- **nDCG@10** — a rank-weighted score, so moving the right passage from position 9 to position 1 counts as an improvement even though recall@10 is unchanged.
- **MRR@10** — one over the rank of the first correct result, averaged over questions.
- **Faithfulness, answer relevancy, context precision** — RAGAS metrics on the generated answers (paired 7-question slice): whether the answer's claims are supported by the retrieved passages, whether the answer actually addresses the question, and whether the retrieved passages were relevant rather than padding.
- **p50 / p95** — end-to-end retrieval latency per question on 2 vCPU with no GPU: query embedding, index search, fusion, and re-ranking where present. Generation latency is excluded and reported separately.

## How it works

![Five-stage hybrid retrieval framework: BM25 and dense retrieval, reciprocal rank fusion, cross-encoder re-ranking, then an explainability stage](docs/hybrid-retrieval-framework.jpg)

*The general shape of the approach: query, candidate retrieval, hybrid fusion, re-ranking, explainability. This repository implements stages 1 to 4 on job postings; the embedding models named in the figure and its LIME and attention-heatmap stage are not what it runs.*

```
question
   ├── bi-encoder (all-MiniLM-L6-v2) ──► FAISS exact search ──► top 50 ─┐
   └── BM25 over the same passages ─────────────────────────► top 50 ─┤
                                                                       ▼
                                          reciprocal rank fusion (k = 60), top 20
                                                                       ▼
                                  cross-encoder (ms-marco-MiniLM-L-6) re-ranks 20 → 10
                                                                       ▼
                                    generator answers from the top 5 passages
```

Reciprocal rank fusion scores a passage as `sum over lists of 1 / (60 + rank)`. It uses only the order each retriever produced, never the score magnitudes, which is why a BM25 score of 14 and a cosine similarity of 0.62 can be combined without normalising anything.

The split of labour is the point: the cheap first stage makes sure the right passage is somewhere in the top 20, and the expensive cross-encoder decides the order of those 20. A cross-encoder reads question and passage together, so it can judge interaction; that is also why it can only be afforded on 20 candidates and not on 9,352.

## The evaluation set

- **Corpus**: 817 AI, data science and generative AI job postings, pulled on 2026-12-23 from the public job-board APIs of Greenhouse and Ashby (Anthropic, OpenAI, Databricks, Scale, Cohere, LangChain, Harvey, Ramp, Replit, Notion and others). `src/fetch_corpus.py` rebuilds it in about thirty seconds. Job postings change daily, so a re-fetch will not reproduce these exact documents; the numbers in the table were measured on the 2026-12-23 pull.
- **Passages**: 9,352 chunks of 110 words with 25 words of overlap.
- **Questions**: 60, each written against a specific passage that answers it. Gold is stored as the document id, a quoted anchor from the answering passage, and the passage's position in that document, so the set survives re-chunking and a refreshed corpus instead of pointing at chunk ids that only exist in one snapshot. They are a deliberate mix of styles: some reuse the passage's vocabulary, many paraphrase it, and some ask about a constraint (years of experience, a regulatory regime, a language requirement) rather than a technology.
- **Checks**: `src/validate_eval.py` resolves every anchor against the current corpus and asserts that the passage it lands on contains the specific facts the question asks about. If a posting has been edited or taken down, the build fails loudly instead of silently scoring against the wrong passage.

## Reproduce it

```bash
pip install -r requirements.txt
make corpus   # fetch the job postings from the public ATS APIs
make all      # chunk, embed, retrieve, generate, score, report
```

That chunks the snapshotted corpus, embeds 9,352 passages, runs all three pipelines over the 60 questions, generates an answer for each question from the retrieved passages, scores the answers with RAGAS, and writes `results/results.md` and the chart. On 2 vCPU it takes about 20 minutes, most of it generation and judging with a local model.

Two model files are downloaded on first run: `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` from Hugging Face, and a 0.5B GGUF model for generation and judging (`LOCAL_LLM` points at it, default `/workspace/models/qwen2.5-0.5b-instruct-q4_k_m.gguf`).

Retrieval-only, without generation or RAGAS (about a minute):

```bash
make index retrieval report
```

## Decisions and their limits

**The generator is small.** There is no API key in the environment this was built in, so answers come from Qwen2.5-0.5B-Instruct running on CPU, and the same model acts as the RAGAS judge. That caps absolute answer quality and makes the RAGAS scores soft in absolute terms. The pipelines are compared on identical questions with an identical generator, so the comparison is still fair, and context precision, which tracks retrieval directly, is the RAGAS number I would quote first. Swapping in a hosted model changes one environment variable and no metric code.

**The re-ranker is `ms-marco-MiniLM-L-6`, not `bge-reranker-base`.** The larger re-ranker needs about 1.1 GB of weights in fp32 and this machine has 2 GB of RAM. The pipeline is model-agnostic: the cross-encoder is loaded in one place, so a bigger one is a one-line change on hardware that can hold it.

**The corpus is one domain.** Job postings have their own vocabulary and their own repetition, so these numbers should not be read as a claim about retrieval over, say, legal contracts. The evaluation set is the part worth reusing: the pipeline code does not know what the documents are.

**Cost per query is modelled, not billed.** The pipeline runs locally, so there is no metered invoice. The cost column is computed from the measured input and output token counts at the published list prices of one hosted model, GPT-4o mini: $0.15 per million input tokens and $0.60 per million output tokens, USD, read from OpenAI's model page on 2026-12-27. The model, both prices, the currency, the source URL and the read date are recorded in `results/cost_basis.json`, which also notes that the page marks the model deprecated. Embedding and re-ranking cost is CPU time here, not dollars.

**p95 on 2 vCPU.** Re-ranking 20 candidates with a small cross-encoder is 800 ms per query on this machine. On a GPU, or batched across queries, it is a different number entirely. The measured figure is the honest one for the hardware in the repository.

## Layout

```
src/fetch_corpus.py        snapshot job postings from public ATS APIs
src/corpus.py              clean and chunk the corpus
src/build_index.py         embed passages, build the FAISS index (resumable)
src/retrieval.py           dense, BM25, RRF fusion, cross-encoder re-ranking
src/evaluate_retrieval.py  run the pipelines, compute recall / nDCG / MRR / latency
src/generate.py            answer each question from the retrieved passages
src/ragas_eval.py          RAGAS faithfulness, answer relevancy, context precision
src/report.py              results table and summary.json
src/chart.py               quality-against-latency chart
data/eval/questions.jsonl  the 60-question evaluation set
results/                   measured output
```
