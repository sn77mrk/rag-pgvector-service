"""FastAPI application (async)."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from qdrant_client import AsyncQdrantClient

from .config import Settings
from .db import Store
from .embeddings import Embedder, HashingEmbedder, OpenAICompatEmbedder
from .llm import LLM, ExtractiveStubLLM, OpenAICompatLLM
from .models import AnswerResponse, IngestResult, SearchRequest, SearchResponse
from .observability import Metrics
from .parsing import UnsupportedFormat
from .qdrant_index import QdrantIndex
from .rerank import CrossEncoderReranker
from .service import RagService


log = logging.getLogger("ragsvc")
PAGE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


async def keep_in_sync(index: QdrantIndex, pause: float) -> None:
    """Background task: empty the outbox, wait, look again. If Qdrant is down the rows stay and are tried again."""
    while True:
        try:
            while await index.sync():
                pass
        except Exception:
            log.exception("Qdrant sync failed, will retry")
        await asyncio.sleep(pause)


def make_embedder(cfg: Settings) -> Embedder:
    if cfg.embed_base_url:
        return OpenAICompatEmbedder(cfg.embed_base_url, cfg.embed_model, cfg.embed_api_key, cfg.embed_dim,
                                    query_prefix=cfg.embed_query_prefix, document_prefix=cfg.embed_document_prefix)
    return HashingEmbedder(cfg.embed_dim)


def make_llm(cfg: Settings) -> LLM:
    if cfg.llm_base_url:
        return OpenAICompatLLM(cfg.llm_base_url, cfg.llm_model, cfg.llm_api_key, reasoning_effort=cfg.llm_reasoning_effort, timeout=cfg.llm_timeout,
                               max_tokens=cfg.llm_max_tokens)
    return ExtractiveStubLLM()


def create_app(settings: Settings | None = None, embedder: Embedder | None = None, llm: LLM | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        emb, model = embedder or make_embedder(cfg), llm or make_llm(cfg)
        reranker = CrossEncoderReranker(cfg.cross_encoder_model) if cfg.reranker == "cross-encoder" else None
        store = await Store.open(cfg.dsn, emb.dim)
        index: QdrantIndex | None = None
        task: asyncio.Task[None] | None = None
        if cfg.vector_backend == "qdrant":
            index = QdrantIndex(store, AsyncQdrantClient(url=cfg.qdrant_url, api_key=cfg.qdrant_api_key))
            await index.setup()
            task = asyncio.create_task(keep_in_sync(index, cfg.qdrant_sync_seconds))
        app.state.service = RagService(store, emb, model, cfg, Metrics(), reranker, vector_search=index.search if index else None)
        try:
            yield
        finally:
            if task and index:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                await index.client.close()
            await store.close()

    app = FastAPI(title="ragsvc", version="0.1.0", lifespan=lifespan)

    def svc(request: Request) -> RagService:
        return request.app.state.service  # type: ignore[no-any-return]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page() -> str:
        return PAGE

    @app.get("/health")
    async def health(s: RagService = Depends(svc)) -> dict[str, object]:
        return {"status": "ok", **await s.store.stats()}

    @app.post("/documents", response_model=IngestResult, status_code=201)
    async def upload(response: Response, file: UploadFile = File(...), s: RagService = Depends(svc)) -> IngestResult:
        data = await file.read(s.cfg.max_upload_bytes + 1)
        if len(data) > s.cfg.max_upload_bytes:
            s.metrics.requests.labels("documents", "413").inc()
            raise HTTPException(413, "file too large")
        try:
            res = await s.ingest_file(file.filename or "upload", data)
        except UnsupportedFormat as e:
            s.metrics.requests.labels("documents", "415").inc()
            raise HTTPException(415, str(e)) from e
        if res.status == "unchanged":
            response.status_code = 200
        s.metrics.requests.labels("documents", str(response.status_code)).inc()
        return res

    @app.delete("/documents/{source:path}", status_code=204)
    async def delete(source: str, s: RagService = Depends(svc)) -> None:
        if not await s.store.delete(source):
            raise HTTPException(404, "unknown document")

    @app.post("/search", response_model=SearchResponse)
    async def search(req: SearchRequest, s: RagService = Depends(svc)) -> SearchResponse:
        res = await s.search(req.query, req.mode, req.top_k, req.rerank)
        s.metrics.requests.labels("search", "200").inc()
        return res

    @app.post("/answer", response_model=AnswerResponse)
    async def answer(req: SearchRequest, agentic: bool = False, s: RagService = Depends(svc)) -> AnswerResponse:
        res = await s.answer(req.query, req.top_k, agentic)
        s.metrics.requests.labels("answer", "200").inc()
        return res

    @app.get("/metrics")
    async def metrics(s: RagService = Depends(svc)) -> Response:
        return Response(s.metrics.render(), media_type="text/plain; version=0.0.4")

    return app
