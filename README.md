# rag-pgvector-service

[![ci](https://github.com/sn77mrk/rag-pgvector-service/actions/workflows/ci.yml/badge.svg)](https://github.com/sn77mrk/rag-pgvector-service/actions/workflows/ci.yml)

An **async RAG service** in Python: FastAPI + Pydantic v2 on top of **Postgres with pgvector**. Documents (Markdown, HTML, PDF)
are parsed, chunked, embedded and stored; questions are answered with **hybrid retrieval** (**BM25 computed in SQL** + vectors, fused with
weighted reciprocal rank fusion), a **reranker**, an LLM call with **tool calling**, a **grounding check**, a **prompt-injection guard** and
**PII redaction**; every stage emits **OpenTelemetry spans and Prometheus metrics**.

| Part | What it does |
|---|---|
| `parsing.py` | Markdown (code fences respected), HTML (nav/script/footer removed, headings kept), PDF (page numbers kept); rejects unsupported / unreadable files |
| `chunking.py` | sentence-packed chunks under a token budget with overlap; never crosses a heading or page boundary; splits over-long sentences |
| `embeddings.py` | `Embedder` protocol; deterministic `HashingEmbedder` (unigram + bigram feature hashing); `OpenAICompatEmbedder` (batching, retries, shape checks) for any OpenAI-compatible `/embeddings` endpoint |
| `db.py` | schema with `vector(N)` + **HNSW** index, generated `tsvector` column + **GIN** index; idempotent ingest by content hash (created / updated / unchanged), cascade delete, vector / full-text / BM25 / hybrid search, refuses to start if the stored vector dimension differs from the embedder's |
| `db.py`, BM25 | Okapi BM25 in one SQL query. Triggers keep document frequencies and lengths in two small tables, in the same transaction as the chunks; older databases are filled in at start |
| `qdrant_index.py` | optional **Qdrant** backend for vector search (`RAG_VECTOR_BACKEND=qdrant`), kept in step with Postgres through a **transactional outbox**; search can be limited to chosen documents |
| `rerank.py` | `Reranker` protocol; `CoverageReranker`: IDF-weighted query-term coverage + term proximity + first-stage rank (no model) |
| `llm.py` | `OpenAICompatLLM` (chat completions, `tools`), a **tool-calling loop** (`search_documents`; unknown tools / malformed arguments become tool errors, step limit), deterministic `ExtractiveStubLLM` for offline tests |
| `guard.py` | injection screening of retrieved chunks (OWASP LLM01-style patterns) and PII redaction (e-mail, IBAN, PESEL, phone) before text reaches the model or the caller |
| `service.py` | the pipeline, plus `check_grounding`: every answer sentence must cite a retrieved passage `[n]` and overlap with it |
| `observability.py` | OpenTelemetry span and Prometheus histogram per stage (`parse`, `chunk`, `embed`, `store`, `retrieve`, `rerank`, `llm`), counters for requests, flagged chunks and ungrounded answers |
| `app.py` | `POST /documents`, `DELETE /documents/{source}`, `POST /search`, `POST /answer[?agentic=true]`, `GET /health`, `GET /metrics`; size limit (413), unsupported type (415), validation (422) |
| `evaluation.py` | the offline evaluation behind the table below |

44 tests (pytest + pytest-asyncio) run against a **real Postgres with pgvector and a real Qdrant** (service containers in CI), `mypy --strict` is clean on `src/`.

## Results

![NDCG@10 per retrieval method](results/retrieval.png)

Benchmark: **1,200 Python standard-library docstrings** stored as 400 Markdown, 400 HTML and 400 PDF files (1,457 chunks), so parsing is part of what is measured.
A query is the first sentence of a docstring; the relevant document is the rest of it. 400 queries, document-level ranking. Weights were chosen on 400 *other* queries ([results/TUNING.md](results/TUNING.md)).

| method | NDCG@10 (95% CI) | Recall@1 | Recall@10 | p50 / p95 ms |
|---|---|---|---|---|
| vector (hashing embeddings) | 0.157 (0.129-0.188) | 0.090 | 0.230 | 2.2 / 2.7 |
| `ts_rank_cd`, the built-in ranking | 0.239 (0.205-0.272) | 0.117 | 0.405 | 13.1 / 39.4 |
| `ts_rank_cd` + vectors + rerank (first release) | 0.359 (0.320-0.400) | 0.223 | 0.502 | 18.0 / 49.2 |
| **BM25 in SQL** | 0.513 (0.473-0.552) | 0.323 | 0.715 | 13.1 / 28.4 |
| BM25 + vectors, equal weights | 0.364 (0.329-0.402) | 0.188 | 0.590 | 16.8 / 31.9 |
| BM25 + rerank (default) | **0.515 (0.476-0.554)** | 0.323 | 0.720 | 17.5 / 32.3 |

* **One change explains the gain.** `ts_rank_cd` ignores how rare a word is, so a match on "return" counts like a match on "semaphore". BM25 uses corpus statistics and more than doubles the keyword stage (0.239 to 0.513) at the same speed.
* **"Hybrid" is not automatically better.** Fusing BM25 with a much weaker vector ranking at equal weights loses 0.15. Each embedder therefore carries its own fusion weight: 0 for the hashing baseline, 1 for a learned model (a starting point, not tuned: I had no such model here).
* **The reranker no longer earns its place.** It repaired `ts_rank_cd`, but on top of BM25 its effect is within noise. It stays as a slot for a cross-encoder.
* The SQL scores are tested against a plain-Python BM25 (equal to 1e-12), and the statistics against a full rebuild after concurrent inserts, replacements, deletes and updates.
* Answer endpoint with the extractive stub (150 queries): 97.3% of answers pass the grounding check, 27.3% cite the gold source. The stub is not a language model; this measures the plumbing, not answer quality.

## pgvector or Qdrant

Same 30,000 vectors, same HNSW settings, exact search as the truth ([results/BACKENDS.md](results/BACKENDS.md)):

| search | pgvector | pgvector, iterative scan | Qdrant |
|---|---|---|---|
| whole collection: recall@10 / p50 | 1.000 / 0.6 ms | | 1.000 / 1.5 ms |
| only 10% of the data (filter): recall@10 / p50 | **0.875** / 0.7 ms | 0.978 / 1.1 ms | **1.000** / 1.6 ms |

* **Without a filter pgvector is enough**, and one database is simpler to run than two.
* **With a filter plain pgvector silently loses results**: it takes the nearest candidates first and drops those that do not match, so on average 8.8 of 10 came back. Iterative scan repairs most of it. Qdrant applies the filter while it walks the graph.
* **Two databases can drift apart.** Ingest never writes to Qdrant. A trigger records each changed document in an outbox table in the same transaction, and a background task copies it. Tests cover a crash half way, a change during a sync, and parallel writers. Deleted text is never returned, even before the sync, because the text is always read from Postgres.

The vectors are synthetic (clusters with noise) and the timings come from one small machine, one query at a time.

## Run

```bash
docker compose up -d db                       # Postgres 16 + pgvector (or any Postgres with the extension)
pip install -r requirements.txt
export RAG_DSN=postgresql://postgres:postgres@localhost:5432/ragtest   # test credentials from docker-compose.yml
PYTHONPATH=src pytest -q && PYTHONPATH=src mypy src
PYTHONPATH=src python scripts/run_eval.py     # about 1 minute, writes results/
PYTHONPATH=src python scripts/tune.py         # how the weights were chosen
PYTHONPATH=src uvicorn ragsvc.app:create_app --factory --port 8000
curl -F file=@notes.md localhost:8000/documents
curl -X POST localhost:8000/answer -H 'content-type: application/json' -d '{"query":"how long does a blocking call wait?"}'
```

Set `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_API_KEY` to use an OpenAI-compatible chat endpoint; without them the offline stub answers.
`docker compose up -d qdrant` and `RAG_VECTOR_BACKEND=qdrant` move vector search to Qdrant (one collection per database).
`RAG_LEXICAL=fts` switches back to the built-in ranking; `RAG_VECTOR_WEIGHT` overrides the fusion weight.

## Limitations (honest list)

* The vector side is a hashing baseline: no pretrained embedding model, learned reranker or cross-encoder was evaluated.
* Writers take turns: every insert or delete updates the one-row `corpus` table, which locks it until commit. Fine for ingest jobs, a bottleneck for many parallel writers.
* The LLM client and the embedding client were tested against mock HTTP transports only, never against a live provider.
* The `Dockerfile` and `docker-compose.yml` were not run in my build environment (CI exercises the same Postgres image as a service container, not the application image).
* The injection guard is a pattern list: it catches common phrasings, not adversarial ones. Redaction patterns are tuned for Polish / EU formats and will miss other PII. This is defence in depth, not a security guarantee.
* The grounding check is lexical overlap, a proxy for faithfulness, not an entailment model. No Ragas / DeepEval / LangFuse integration: the evaluation is my own code.
* One benchmark (docstring sentence -> passage), single run, no authentication, no multi-tenancy, no async ingestion queue, no migrations tool (the schema is created with `IF NOT EXISTS`).
