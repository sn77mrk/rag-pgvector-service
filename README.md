# rag-pgvector-service

[![ci](https://github.com/sn77mrk/rag-pgvector-service/actions/workflows/ci.yml/badge.svg)](https://github.com/sn77mrk/rag-pgvector-service/actions/workflows/ci.yml)

An **async RAG service** in Python: FastAPI + Pydantic v2 on top of **Postgres with pgvector**. Documents (Markdown, HTML, PDF)
are parsed, chunked, embedded and stored; questions are answered with **hybrid retrieval** (**BM25 computed in SQL** + vectors, fused with
weighted reciprocal rank fusion), a **reranker**, an LLM call with **tool calling**, a **grounding check**, a **prompt-injection guard** and
**PII redaction**; every stage emits **OpenTelemetry spans and Prometheus metrics**. Measured with **real embedding models and real language models**.

```bash
docker compose up -d --build --wait && python3 scripts/load_demo.py     # then open http://localhost:8000 and ask
```

| Part | What it does |
|---|---|
| `parsing.py` | Markdown (code fences respected), HTML (nav/script/footer removed, headings kept), PDF (page numbers kept); rejects unsupported / unreadable files |
| `chunking.py` | sentence-packed chunks under a token budget with overlap; never crosses a heading or page boundary; splits over-long sentences |
| `embeddings.py` | `Embedder` protocol; deterministic `HashingEmbedder` (unigram + bigram feature hashing); `OpenAICompatEmbedder` (batching, retries, shape checks) for any OpenAI-compatible `/embeddings` endpoint, with separate prefixes for questions and passages |
| `db.py` | schema with `vector(N)` + **HNSW** index, generated `tsvector` column + **GIN** index; idempotent ingest by content hash (created / updated / unchanged), cascade delete, vector / full-text / BM25 / hybrid search, refuses to start if the stored vector dimension differs from the embedder's |
| `db.py`, BM25 | Okapi BM25 in one SQL query. Triggers keep document frequencies and lengths in two small tables, in the same transaction as the chunks; older databases are filled in at start |
| `qdrant_index.py` | optional **Qdrant** backend for vector search (`RAG_VECTOR_BACKEND=qdrant`), kept in step with Postgres through a **transactional outbox**; search can be limited to chosen documents |
| `rerank.py` | `Reranker` protocol; `CoverageReranker` (no model) and `CrossEncoderReranker` (a small ONNX transformer, optional) |
| `llm.py` | `OpenAICompatLLM` (chat completions, `tools`), a **tool-calling loop** (`search_documents`; unknown tools / malformed arguments become tool errors, step limit), deterministic `ExtractiveStubLLM` for offline tests |
| `guard.py` | injection screening of retrieved chunks (OWASP LLM01-style patterns) and PII redaction (e-mail, IBAN, PESEL, phone) before text reaches the model or the caller |
| `service.py` | the pipeline, plus `check_grounding`: every answer sentence must cite a retrieved passage `[n]` and overlap with it |
| `observability.py` | OpenTelemetry span and Prometheus histogram per stage (`parse`, `chunk`, `embed`, `store`, `retrieve`, `rerank`, `llm`), counters for requests, flagged chunks and ungrounded answers |
| `app.py` | `POST /documents`, `DELETE /documents/{source}`, `POST /search`, `POST /answer[?agentic=true]`, `GET /health`, `GET /metrics`; size limit (413), unsupported type (415), validation (422) |
| `page.html` | a one-page interface: question, answer, sources, result of the checks |
| `evaluation.py`, `scripts/eval_models.py`, `scripts/eval_judges.py` | the evaluation behind the tables below |

60 tests (pytest + pytest-asyncio) run against a **real Postgres with pgvector and a real Qdrant** (service containers in CI), `mypy --strict` is clean on `src/`. CI also builds the application image, loads 1,229 documents and asks a question.

## Does it find the right document?

![NDCG@10 per retrieval method](results/retrieval.png)

Benchmark: **1,200 Python standard-library docstrings** stored as 400 Markdown, 400 HTML and 400 PDF files, so parsing is part of what is measured.
A query is the first sentence of a docstring; the relevant document is the rest of it. 400 queries; every weight was chosen on 400 *other* queries.
The last column uses 48 questions written for this project in other words than the documents.

| method | NDCG@10 (95% CI) | questions: right document in the top 5 | median ms |
|---|---|---|---|
| `ts_rank_cd`, the built-in Postgres ranking | 0.239 (0.205–0.272) | | 13 |
| BM25 in SQL | 0.513 (0.473–0.552) | 73% | 14 |
| BM25 + cross-encoder | 0.541 (0.500–0.581) | 88% | 878 |
| BM25 + embeddinggemma | 0.671 (0.637–0.709) | 88% | 47 |
| **embeddinggemma alone** | **0.709 (0.675–0.744)** | 90% | 36 |

* **BM25 instead of `ts_rank_cd` doubled the keyword search at the same speed.** The built-in ranking ignores how rare a word is, so a match on "return" counts like a match on "semaphore".
* **The embedding model matters more than the fusion.** all-minilm and nomic-embed-text alone are level with BM25, embeddinggemma is far ahead ([all four models](results/MODELS.md)).
* **"Hybrid" is not automatically better.** Keywords help the two weaker embedding models and pull the best one down. The service still mixes them, with four times the weight on the vectors, because exact names and codes are a known weak spot of embeddings; this benchmark does not test that.
* **A cross-encoder is not automatically better either.** It improves BM25, costs 0.8 s on a CPU, and makes the results of the best embedding model worse. It is off by default.
* The SQL scores are tested against a plain-Python BM25 (equal to 1e-12), and the statistics against a full rebuild after concurrent writes.

## Is the answer right?

60 questions, each answered twice by the same model: from memory, and with this service (embeddinggemma + BM25, five passages).
48 have a known answer in one document. The other 12 cannot be answered from the documents, and the right reply is to say so.

| model | right from memory | right with retrieval | says "I cannot answer" when it should | cites the expected document |
|---|---|---|---|---|
| qwen3.5:4b | 10 / 48 | **42 / 48** (75%–94%) | 12 / 12 | 32 / 48 |
| ministral-3:3b | 6 / 48 | **33 / 48** (55%–80%) | 12 / 12 | 28 / 48 |

* **Retrieval gives four to five times as many right answers.** Of the six misses of qwen3.5:4b, three are documents that the search did not put among the five passages.
* **The smaller model fails by refusing**, not by inventing: 12 of its 15 misses are "I cannot answer", and the other three are partly right. That is the safer mistake.
* **The grounding check is too strict.** It compares words, so it also rejected 5 of the 42 right answers of qwen3.5:4b that used other words than the source. There were too few wrong answers to say how many it catches.
* **The first version of this table was wrong.** A rule scored the answers: the expected facts have to appear in the text. It counted 19 answers from memory as right for qwen3.5:4b, for example one that mentioned `raw` only in "raw file content".
  An AI assistant then read every answer next to its document. 24 labels changed, each with a reason in [data/answer_labels.jsonl](data/answer_labels.jsonl).
* Every answer is stored in [results/models](results/models), every miss is listed in [results/MODELS.md](results/MODELS.md). granite4:3b was started too, but did not finish in the time I gave it and is not reported.

## Can a ready-made metric find the wrong answers?

The labels make it possible to test the metrics themselves. 140 stored answers (91 right, 49 wrong) were scored by **Ragas**, **DeepEval** and one plain question
("is this answer right according to the document?"). Each saw the document that holds the answer. Two small judge models, same client, same settings ([all results](results/JUDGES.md)):

| metric, judge qwen3.5:4b | AUC, answers from memory (95% CI) | wrong answers caught | right answers stopped | median s |
|---|---|---|---|---|
| **one plain question** | **0.89** (0.76–0.98) | **47 / 49** | 4 / 91 | 10 |
| DeepEval `GEval`, own criteria | 0.83 (0.75–0.91) | 30 / 49 | 1 / 91 | 12 |
| DeepEval `FaithfulnessMetric` | 0.79 (0.64–0.90) | 28 / 49 | 6 / 91 | 71 |
| Ragas `Faithfulness` | 0.77 (0.61–0.90) | 42 / 49 | 23 / 91 | 71 |
| share of words found in the document, no model | 0.60 (0.39–0.78) | 47 / 49 | 26 / 91 | 0 |

AUC is the chance that a right answer scores higher than a wrong one; 0.5 is a coin flip. "Caught" and "stopped" mean a score below 0.5.

* **Here one plain question beat both faithfulness metrics and was seven times faster.** In a paired comparison the lead holds over Ragas (+0.12, 95% CI 0.03 to 0.21) and only just over DeepEval (+0.10, 0.00 to 0.20). It does not hold over `GEval` (+0.06, −0.08 to 0.17).
* **Faithfulness is another question than correctness.** DeepEval's metric only counts claims that contradict the document, so an answer about another tool passes. Ragas wants every claim to be in the document, so it stops right answers that are very short or add a detail.
* **The result depends on the judge.** With gemma3:4b the same plain question caught only 15 of 49, and `GEval` was the best metric. A judge has to be tested on labelled answers before its scores are used.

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
docker compose up -d --build --wait           # Postgres + the service; answers come from a stub that copies the best sentence
python3 scripts/load_demo.py                  # fills it with 1,229 documents; then open http://localhost:8000

# the same with real models from Ollama on this machine (downloads about 4 GB)
docker compose -f docker-compose.yml -f docker-compose.models.yml up -d --build --wait

# development
docker compose up -d db && pip install -r requirements.txt
PYTHONPATH=src pytest -q && PYTHONPATH=src mypy src
PYTHONPATH=src python scripts/run_eval.py     # about 1 minute, writes results/
```

`RAG_EMBED_BASE_URL` / `_MODEL` / `_DIM` and `RAG_LLM_BASE_URL` / `_MODEL` / `_API_KEY` connect any OpenAI-compatible endpoint; `docker-compose.models.yml` shows all settings.
The model evaluation runs in GitHub Actions ([answers](.github/workflows/eval-models.yml), [metrics](.github/workflows/eval-judges.yml)) on a free runner without a GPU.
`docker compose up -d qdrant` and `RAG_VECTOR_BACKEND=qdrant` move vector search to Qdrant (one collection per database).
`RAG_LEXICAL=fts` switches back to the built-in ranking; `RAG_VECTOR_WEIGHT` overrides the fusion weight.

## Limitations (honest list)

* The benchmark is public Python documentation, which embedding and language models have probably seen in training. Private documents can give other numbers.
* The questions, the expected facts and the scoring rules were written for this project; 60 questions give wide intervals. One run per model.
* The corrected labels come from an AI assistant that read the answers, not from independent human annotators. qwen3.5:4b as a judge also scored its own answers.
* The metrics were tested on answers from memory, because retrieval left only one wrong answer. Errors of a working RAG system are rarer and harder to see.
* Only small open-weight models were measured, no hosted API. A larger judge can change the order of the metrics.
* Writers take turns: every insert or delete updates the one-row `corpus` table, which locks it until commit. Fine for ingest jobs, a bottleneck for many parallel writers.
* The injection guard is a pattern list: it catches common phrasings, not adversarial ones. Redaction patterns are tuned for Polish / EU formats and will miss other PII. This is defence in depth, not a security guarantee.
* The grounding check is lexical overlap, a proxy for faithfulness, not an entailment model.
* No authentication, no multi-tenancy, no migrations tool (the schema is created with `IF NOT EXISTS`).
