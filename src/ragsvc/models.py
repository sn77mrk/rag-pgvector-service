"""Pydantic v2 request / response schemas."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SearchMode = Literal["vector", "bm25", "fts", "hybrid"]


class Hit(BaseModel):
    model_config = ConfigDict(frozen=True)
    chunk_id: int
    document_id: int
    source: str
    heading: str | None = None
    page: int | None = None
    content: str
    score: float


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    mode: SearchMode = "hybrid"
    top_k: int = Field(5, ge=1, le=50)
    rerank: bool = True

    @field_validator("query")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 2:
            raise ValueError("query too short")
        return v


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    hits: list[Hit]
    latency_ms: float


class Citation(BaseModel):
    n: int
    chunk_id: int
    source: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    flagged_chunks: list[int] = Field(default_factory=list, description="chunks dropped by the injection guard")
    grounded: bool = Field(description="every cited number refers to a retrieved chunk and each sentence overlaps its source")
    steps: int = 1


class IngestResult(BaseModel):
    source: str
    document_id: int
    chunks: int
    status: Literal["created", "updated", "unchanged"]
