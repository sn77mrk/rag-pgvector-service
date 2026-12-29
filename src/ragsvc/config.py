from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven settings (prefix RAG_). The default DSN matches docker-compose.yml (test credentials)."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    dsn: str = "postgresql://postgres:postgres@localhost:5432/ragtest"
    embed_dim: int = Field(256, ge=16, le=4096)
    embed_base_url: str | None = None        # OpenAI-compatible endpoint; None -> hashing baseline
    embed_model: str = "embeddinggemma"
    embed_api_key: str | None = None
    embed_query_prefix: str = ""             # many retrieval models expect a different prefix for questions and for passages
    embed_document_prefix: str = ""
    reranker: Literal["coverage", "cross-encoder"] = "coverage"
    cross_encoder_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    chunk_tokens: int = Field(120, ge=20, le=2000)
    chunk_overlap: int = Field(20, ge=0)
    candidate_depth: int = Field(40, ge=5, le=500)
    lexical: Literal["bm25", "fts"] = "bm25"      # keyword stage of hybrid search
    vector_weight: float | None = Field(None, ge=0)   # None -> the embedder's own fusion_weight
    vector_backend: Literal["pgvector", "qdrant"] = "pgvector"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_sync_seconds: float = Field(1.0, gt=0)   # pause between two looks at the outbox
    top_k: int = Field(5, ge=1, le=50)
    llm_base_url: str | None = None          # OpenAI-compatible endpoint; None -> deterministic extractive stub
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_reasoning_effort: str | None = None  # for example "none" to switch thinking off
    llm_timeout: float = Field(60, gt=0)
    llm_max_tokens: int = Field(500, ge=1)   # a small model can repeat itself without end
    max_upload_bytes: int = 5_000_000
