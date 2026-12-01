# rag-pgvector-service

An **async RAG service** in Python: FastAPI + Pydantic v2 on top of **Postgres with pgvector**. Documents (Markdown, HTML, PDF)
are parsed, chunked, embedded and stored; questions are answered with **hybrid retrieval** (vector + Postgres full-text, fused with
reciprocal rank fusion), a **reranker**, an LLM call with **tool calling**, a **grounding check**, a **prompt-injection guard** and
**PII redaction**; every stage emits **OpenTelemetry spans and Prometheus metrics**.

| Part | What it does |
|---|---|
| `parsing.py` | Markdown (code fences respected), HTML (nav/script/footer removed, headings kept), PDF (page numbers kept); rejects unsupported / unreadable files |
| `chunking.py` | sentence-packed chunks under a token budget with overlap; never crosses a heading or page boundary; splits over-long sentences |
| `embeddings.py` | `Embedder` protocol; deterministic `HashingEmbedder` (unigram + bigram feature hashing); `OpenAICompatEmbedder` (batching, retries, shape checks) for any OpenAI-compatible `/embeddings` endpoint |
| `db.py` | schema with `vector(N)` + **HNSW** index, generated `tsvector` column + **GIN** index; idempotent ingest by content hash (created / updated / unchanged), cascade delete, vector / full-text / hybrid search, refuses to start if the stored vector dimension differs from the embedder's |
| `rerank.py` | `Reranker` protocol; `CoverageReranker`: IDF-weighted query-term coverage + term proximity + first-stage rank (no model) |
| `llm.py` | `OpenAICompatLLM` (chat completions, `tools`), a **tool-calling loop** (`search_documents`; unknown tools / malformed arguments become tool errors, step limit), deterministic `ExtractiveStubLLM` for offline tests |
| `guard.py` | injection screening of retrieved chunks (OWASP LLM01-style patterns) and PII redaction (e-mail, IBAN, PESEL, phone) before text reaches the model or the caller |
| `service.py` | the pipeline, plus `check_grounding`: every answer sentence must cite a retrieved passage `[n]` and overlap with it |
| `observability.py` | OpenTelemetry span and Prometheus histogram per stage (`parse`, `chunk`, `embed`, `store`, `retrieve`, `rerank`, `llm`), counters for requests, flagged chunks and ungrounded answers |
| `app.py` | `POST /documents`, `DELETE /documents/{source}`, `POST /search`, `POST /answer[?agentic=true]`, `GET /health`, `GET /metrics`; size limit (413), unsupported type (415), validation (422) |
| `evaluation.py` | the offline evaluation behind the table below |

31 tests (pytest + pytest-asyncio) run against a **real Postgres with pgvector** (CI uses the `pgvector/pgvector:pg16` service container), `mypy --strict` is clean on `src/`.

## Results

Benchmark: **1 200 Python standard-library docstrings** stored as 400 Markdown, 400 HTML and 400 PDF files (1 457 chunks), so parsing is part of what is measured.
A query is the first sentence of a docstring; the relevant document is the rest of it (one relevant document per query, no shared text). 400 queries, document-level ranking.
`results/REPORT.md` has the generated table, `results/report.json` the raw numbers.

| method | NDCG@10 (95% CI) | Recall@1 | Recall@5 | Recall@10 | MRR | p50 / p95 ms |
|---|---|---|---|---|---|---|
| vector (hashing embeddings) | 0.155 (0.127-0.186) | 0.085 | 0.193 | 0.230 | 0.137 | 1.3 / 1.8 |
| full-text (tsvector, OR query) | 0.239 (0.205-0.272) | 0.117 | 0.278 | 0.405 | 0.198 | 9.1 / 28.7 |
| hybrid (RRF) | 0.273 (0.238-0.310) | 0.163 | 0.323 | 0.410 | 0.238 | 10.5 / 30.6 |
| hybrid + rerank | **0.359 (0.320-0.400)** | 0.223 | 0.427 | 0.502 | 0.318 | 11.6 / 31.0 |

* Each stage helps: fusion adds +0.034 NDCG@10 over the best single retriever and the reranker adds another +0.086 (the confidence intervals of first-stage-only and reranked do not overlap).
* **The first stage is weak, and it is easy to see why.** Postgres `ts_rank_cd` ignores corpus-wide term statistics, so an OR query ranks documents that match a common word like a rare one. The reranker (which computes IDF inside the candidate set) partly repairs this.
  For comparison, a proper BM25 over the same task in my [context-pack-lab](https://github.com/sn77mrk/context-pack-lab) reaches NDCG@10 0.50 on the stdlib corpus (different chunking and a smaller set of 614 test queries, so only roughly comparable).
  Putting BM25 scoring into the full-text stage would be the first thing to improve.
* **The vector side is a hashing baseline, not a neural model**: the build environment could not download any pretrained embedding model. Real embeddings would very likely beat it; the `Embedder` interface and the OpenAI-compatible client exist so one can be plugged in, but I only tested that client against a mock transport.
* Answer endpoint with the extractive stub (150 queries): 98.0% of answers pass the grounding check, but only 22.7% cite the gold source. The stub is not a language model and the first sentence of a docstring is a hard question; this measures the plumbing (citations, grounding, refusals), not answer quality.

## Run

```bash
docker compose up -d db                       # Postgres 16 + pgvector (or any Postgres with the extension)
pip install -r requirements.txt
export RAG_DSN=postgresql://postgres:postgres@localhost:5432/ragtest   # test credentials from docker-compose.yml
PYTHONPATH=src pytest -q && PYTHONPATH=src mypy src
PYTHONPATH=src python scripts/run_eval.py     # about 1 minute, writes results/
PYTHONPATH=src uvicorn ragsvc.app:create_app --factory --port 8000
curl -F file=@notes.md localhost:8000/documents
curl -X POST localhost:8000/answer -H 'content-type: application/json' -d '{"query":"how long does a blocking call wait?"}'
```

Set `RAG_LLM_BASE_URL`, `RAG_LLM_MODEL`, `RAG_LLM_API_KEY` to use an OpenAI-compatible chat endpoint; without them the offline stub answers.

## Limitations (honest list)

* No pretrained embedding model was used or evaluated (see above); no learned reranker or cross-encoder.
* The LLM client and the embedding client were tested against mock HTTP transports only, never against a live provider.
* The `Dockerfile` and `docker-compose.yml` were not run in my build environment (CI exercises the same Postgres image as a service container, not the application image).
* The injection guard is a pattern list: it catches common phrasings, not adversarial ones. Redaction patterns are tuned for Polish / EU formats and will miss other PII. This is defence in depth, not a security guarantee.
* The grounding check is lexical overlap, a proxy for faithfulness, not an entailment model. No Ragas / DeepEval / LangFuse integration: the evaluation is my own code.
* One benchmark (docstring sentence -> passage), single run, no authentication, no multi-tenancy, no async ingestion queue, no migrations tool (the schema is created with `IF NOT EXISTS`).
