# ragsvc evaluation

1200 documents (400 Markdown, 400 HTML, 400 PDF), 1457 chunks, 400 queries; ingest 8.9 s. Query = first sentence of a standard-library docstring, relevant document = the rest of that docstring (one relevant document per query).

| method | NDCG@10 (95% CI) | Recall@1 | Recall@5 | Recall@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| vector (hashing embeddings) | 0.157 (0.129-0.188) | 0.090 | 0.193 | 0.230 | 0.140 | 2.2 | 2.7 |
| ts_rank_cd (built-in ranking) | 0.239 (0.205-0.272) | 0.117 | 0.278 | 0.405 | 0.198 | 13.1 | 39.4 |
| ts_rank_cd + vectors + rerank (first release) | 0.359 (0.320-0.400) | 0.223 | 0.427 | 0.502 | 0.318 | 18.0 | 49.2 |
| BM25 in SQL | 0.513 (0.473-0.552) | 0.323 | 0.618 | 0.715 | 0.454 | 13.1 | 28.4 |
| BM25 + vectors, equal weights | 0.364 (0.329-0.402) | 0.188 | 0.425 | 0.590 | 0.306 | 16.8 | 31.9 |
| BM25 + rerank (default) | 0.515 (0.476-0.554) | 0.323 | 0.615 | 0.720 | 0.454 | 17.5 | 32.3 |

Answer endpoint with the extractive stub LLM (150 queries): grounded 97.3%, cites the gold source 27.3%, refuses 0.0%.
