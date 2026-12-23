# Results

Retrieval metrics: all 60 questions. RAGAS metrics: 7 questions (paired across pipelines).

| Pipeline | Recall@1 | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | p50 (ms) | p95 (ms) | Faithfulness | Answer relevancy | Context precision | Cost / query (USD) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense only (baseline) | 0.233 | 0.483 | 0.567 | 0.381 | 0.323 | 10.3 | 24.1 | 1.000 | 0.230 | 0.773 | $0.000091 |
| Hybrid: dense + BM25, RRF | 0.350 | 0.817 | 0.933 | 0.643 | 0.549 | 24.2 | 32.6 | n/a | n/a | n/a | n/a |
| Hybrid + cross-encoder re-rank | 0.583 | 0.967 | 0.983 | 0.811 | 0.752 | 668.4 | 787.7 | 1.000 | 0.294 | 0.881 | $0.000103 |

Latency is end-to-end retrieval time per question on 2 vCPU, no GPU: query embedding, index search, fusion and, where present, re-ranking. Generation latency and cost are excluded from p50/p95 and reported separately.
