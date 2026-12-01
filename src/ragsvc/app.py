"""FastAPI application (async)."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile

from .config import Settings
from .db import Store
from .embeddings import Embedder, HashingEmbedder, OpenAICompatEmbedder
from .llm import LLM, ExtractiveStubLLM, OpenAICompatLLM
from .models import AnswerResponse, IngestResult, SearchRequest, SearchResponse
from .observability import Metrics
from .parsing import UnsupportedFormat
from .service import RagService


def create_app(settings: Settings | None = None, embedder: Embedder | None = None, llm: LLM | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        emb = embedder or HashingEmbedder(cfg.embed_dim)
        model: LLM = llm or (OpenAICompatLLM(cfg.llm_base_url, cfg.llm_model, cfg.llm_api_key) if cfg.llm_base_url else ExtractiveStubLLM())
        store = await Store.open(cfg.dsn, emb.dim)
        app.state.service = RagService(store, emb, model, cfg, Metrics())
        try:
            yield
        finally:
            await store.close()

    app = FastAPI(title="ragsvc", version="0.1.0", lifespan=lifespan)

    def svc(request: Request) -> RagService:
        return request.app.state.service  # type: ignore[no-any-return]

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
