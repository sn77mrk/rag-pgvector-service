# ragsvc evaluation

200 documents (67 Markdown, 67 HTML, 66 PDF), 264 chunks, 100 queries; ingest 1.2 s. Query = first sentence of a standard-library docstring, relevant document = the rest of that docstring (one relevant document per query).

| method | NDCG@10 (95% CI) | Recall@1 | Recall@5 | Recall@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| vector (hashing embeddings) | 0.340 (0.269-0.419) | 0.200 | 0.400 | 0.490 | 0.302 | 0.9 | 1.2 |
| full-text (tsvector, OR query) | 0.431 (0.362-0.503) | 0.210 | 0.530 | 0.700 | 0.355 | 2.3 | 3.9 |
| hybrid RRF | 0.497 (0.412-0.582) | 0.390 | 0.550 | 0.620 | 0.470 | 3.2 | 4.8 |
| hybrid RRF + rerank | 0.596 (0.512-0.680) | 0.470 | 0.680 | 0.720 | 0.563 | 4.5 | 7.0 |

Answer endpoint with the extractive stub LLM (50 queries): grounded 100.0%, cites the gold source 38.0%, refuses 0.0%.
