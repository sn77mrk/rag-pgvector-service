# pgvector 1.0.0 and Qdrant 1.15.5

Recorded in GitHub Actions on 29 December 2026 (`scripts/compare_vector_backends.py`; every CI run repeats it).

30,000 vectors, 256 dimensions, 200 queries one at a time, HNSW m=16, ef_construct=100, ef_search=100.

| search | backend | recall@10 | results returned (of 10) | p50 ms | p95 ms |
|---|---|---|---|---|---|
| no filter | pgvector | 1.000 | 10.0 | 0.6 | 0.9 |
| no filter | Qdrant | 1.000 | 10.0 | 1.5 | 2.1 |
| filter, 10% of the data | pgvector | 0.875 | 8.8 | 0.7 | 1.0 |
| filter, 10% of the data | pgvector, iterative scan | 0.978 | 10.0 | 1.1 | 1.8 |
| filter, 10% of the data | Qdrant | 1.000 | 10.0 | 1.6 | 2.2 |
| filter, 1% of the data | pgvector | 1.000 | 10.0 | 0.2 | 0.2 |
| filter, 1% of the data | pgvector, iterative scan | 1.000 | 10.0 | 0.2 | 0.2 |
| filter, 1% of the data | Qdrant | 1.000 | 10.0 | 1.4 | 1.5 |

How Postgres ran the filtered queries: 10% tenant: HNSW index; 1% tenant: exact, over the tenant's rows.
Time until searchable with an index: pgvector 4 s (index build only), Qdrant 4 s (upload and index).
