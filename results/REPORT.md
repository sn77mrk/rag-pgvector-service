# ragsvc evaluation

1200 documents (400 Markdown, 400 HTML, 400 PDF), 1457 chunks, 400 queries; ingest 6.4 s. Query = first sentence of a standard-library docstring, relevant document = the rest of that docstring (one relevant document per query).

| method | NDCG@10 (95% CI) | Recall@1 | Recall@5 | Recall@10 | MRR | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| vector (hashing embeddings) | 0.155 (0.127-0.186) | 0.085 | 0.193 | 0.230 | 0.137 | 1.3 | 1.8 |
| full-text (tsvector, OR query) | 0.239 (0.205-0.272) | 0.117 | 0.278 | 0.405 | 0.198 | 9.1 | 28.7 |
| hybrid RRF | 0.273 (0.238-0.310) | 0.163 | 0.323 | 0.410 | 0.238 | 10.5 | 30.6 |
| hybrid RRF + rerank | 0.359 (0.320-0.400) | 0.223 | 0.427 | 0.502 | 0.318 | 11.6 | 31.0 |

Answer endpoint with the extractive stub LLM (150 queries): grounded 98.0%, cites the gold source 22.7%, refuses 0.0%.
