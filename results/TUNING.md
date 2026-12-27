# Tuning

400 development queries (not used in REPORT.md), 1,200 documents. NDCG@10.

## Weight of the hashing-vector ranking in the fusion

| weight | NDCG@10 |
|---|---|
| 0.0 | 0.500 |
| 0.1 | 0.481 |
| 0.25 | 0.439 |
| 0.5 | 0.402 |
| 1.0 | 0.363 |

Chosen: 0.0.

## Reranker weights (query-term coverage, proximity, first-stage rank)

| coverage | proximity | first stage | NDCG@10 |
|---|---|---|---|
| no reranker | | | 0.500 |
| 0.0 | 0.0 | 1.0 | 0.500 |
| 0.2 | 0.0 | 0.8 | 0.500 |
| 0.4 | 0.0 | 0.6 | 0.498 |
| 0.2 | 0.1 | 0.7 | 0.498 |
| 0.1 | 0.0 | 0.9 | 0.498 |
| 0.1 | 0.1 | 0.8 | 0.498 |
| 0.0 | 0.1 | 0.9 | 0.497 |
| 0.4 | 0.1 | 0.5 | 0.494 |
| 0.4 | 0.2 | 0.4 | 0.487 |
| 0.6 | 0.0 | 0.4 | 0.487 |
| 0.2 | 0.2 | 0.6 | 0.487 |
| 0.0 | 0.2 | 0.8 | 0.486 |
| 0.1 | 0.2 | 0.7 | 0.486 |
| 0.6 | 0.1 | 0.3 | 0.485 |
| 0.6 | 0.2 | 0.2 | 0.470 |
