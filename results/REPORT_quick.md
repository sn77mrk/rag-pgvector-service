# ragsvc evaluation

200 documents (67 Markdown, 67 HTML, 66 PDF), 264 chunks, 100 queries; ingest 1.3 s. Query = first sentence of a standard-library docstring, relevant document = the rest of that docstring (one relevant document per query).

| method | NDCG@10 (95% CI) | Recall@1 | Recall@5 | Recall@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| vector (hashing embeddings) | 0.340 (0.269-0.419) | 0.200 | 0.400 | 0.490 | 0.302 | 1.4 | 2.0 |
| ts_rank_cd (built-in ranking) | 0.431 (0.362-0.503) | 0.210 | 0.530 | 0.700 | 0.355 | 2.7 | 4.8 |
| ts_rank_cd + vectors + rerank (first release) | 0.596 (0.512-0.680) | 0.470 | 0.680 | 0.720 | 0.563 | 6.0 | 8.6 |
| BM25 in SQL | 0.663 (0.592-0.737) | 0.510 | 0.730 | 0.800 | 0.625 | 4.6 | 7.3 |
| BM25 + vectors, equal weights | 0.550 (0.470-0.630) | 0.420 | 0.580 | 0.720 | 0.509 | 6.4 | 9.6 |
| BM25 + rerank (default) | 0.666 (0.597-0.740) | 0.510 | 0.740 | 0.810 | 0.625 | 7.8 | 11.4 |

Answer endpoint with the extractive stub LLM (50 queries): grounded 100.0%, cites the gold source 40.0%, refuses 0.0%.
