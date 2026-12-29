"""The RAG pipeline: ingest -> (embed, store) and search / answer with rerank, guard and grounding check."""
from __future__ import annotations

import re
import time
from typing import Any

from .chunking import chunk_sections
from .config import Settings
from .db import Store, VectorSearch
from .embeddings import Embedder
from .guard import redact_pii, screen_hits
from .llm import LLM, SEARCH_TOOL, SYSTEM_PROMPT, run_tool_loop
from .models import AnswerResponse, Citation, Hit, IngestResult, SearchMode, SearchResponse
from .observability import Metrics, timed
from .parsing import parse
from .rerank import CoverageReranker, Reranker

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")          # [2] and [1, 3]
_REFUSAL = re.compile(r"\bI (cannot|could not|can't) (answer|find|finish)", re.I)
_W = re.compile(r"[a-z0-9]{3,}")


def cited(text: str) -> list[int]:
    return [int(n) for group in _CITE.findall(text) for n in group.split(",")]


def build_context(hits: list[Hit]) -> str:
    return "\n".join(f"[{i}] {redact_pii(h.content)[0]}" for i, h in enumerate(hits, 1))


def check_grounding(answer: str, hits: list[Hit], min_overlap: float = 0.5) -> bool:
    """Cheap faithfulness proxy: every answer sentence cites at least one retrieved passage ([n] must exist) and
    shares at least `min_overlap` of its content words with a cited passage. A refusal needs no source."""
    answer = re.sub(r"([.!?])\s*((?:\[[\d, ]+\]\s*)+)", r" \2\1 ", answer.strip())          # "text. [1]" -> "text [1]."
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    if not sentences:
        return False
    for s in sentences:
        if _REFUSAL.search(s):
            continue
        cites = cited(s)
        if not cites or any(c < 1 or c > len(hits) for c in cites):
            return False
        words = set(_W.findall(_CITE.sub("", s).lower()))
        if not words:
            return False
        if not any(len(words & set(_W.findall(hits[c - 1].content.lower()))) / len(words) >= min_overlap for c in cites):
            return False
    return True


class RagService:
    def __init__(self, store: Store, embedder: Embedder, llm: LLM, settings: Settings,
                 metrics: Metrics | None = None, reranker: Reranker | None = None, vector_search: VectorSearch | None = None):
        self.store, self.embedder, self.llm, self.cfg = store, embedder, llm, settings
        self.metrics = metrics or Metrics()
        self.reranker = reranker or CoverageReranker()
        self.vector_search = vector_search or store.search_vector

    async def ingest_file(self, filename: str, data: bytes, title: str | None = None) -> IngestResult:
        with timed(self.metrics, "parse", filename=filename):
            sections = parse(filename, data)
        with timed(self.metrics, "chunk"):
            chunks = chunk_sections(sections, self.cfg.chunk_tokens, self.cfg.chunk_overlap)
        with timed(self.metrics, "embed", n=len(chunks)):
            vectors = await self.embedder.embed([c.text for c in chunks])
        with timed(self.metrics, "store"):
            return await self.store.ingest(filename, title or filename, data, chunks, vectors)

    async def retrieve(self, query: str, mode: SearchMode, top_k: int, rerank: bool) -> list[Hit]:
        depth = max(self.cfg.candidate_depth, top_k)
        with timed(self.metrics, "retrieve", mode=mode):
            if mode in ("bm25", "fts"):
                hits = await self.store.search_lexical(query, depth, mode)
            else:
                qv = await self.embedder.embed_query(query)
                weight = self.embedder.fusion_weight if self.cfg.vector_weight is None else self.cfg.vector_weight
                hits = (await self.vector_search(qv, depth) if mode == "vector"
                        else await self.store.search_hybrid(query, qv, depth, depth, self.cfg.lexical, weight, self.vector_search))
        if rerank:
            with timed(self.metrics, "rerank", n=len(hits)):
                return await self.reranker.rerank(query, hits, top_k)
        return hits[:top_k]

    async def search(self, query: str, mode: SearchMode = "hybrid", top_k: int | None = None, rerank: bool = True) -> SearchResponse:
        t0 = time.perf_counter()
        hits = await self.retrieve(query, mode, top_k or self.cfg.top_k, rerank)
        return SearchResponse(query=query, mode=mode, hits=hits, latency_ms=(time.perf_counter() - t0) * 1000)

    async def answer(self, query: str, top_k: int | None = None, agentic: bool = False) -> AnswerResponse:
        k = top_k or self.cfg.top_k
        hits = await self.retrieve(query, "hybrid", k, True)
        screened = screen_hits(hits)
        self.metrics.flagged.inc(len(screened.flagged))
        used = screened.kept
        steps = 1
        if agentic:
            collected: list[Hit] = list(used)

            async def search_tool(q: str) -> str:
                new = screen_hits(await self.retrieve(q, "hybrid", k, True))
                self.metrics.flagged.inc(len(new.flagged))
                for h in new.kept:
                    if all(h.chunk_id != c.chunk_id for c in collected):
                        collected.append(h)
                return build_context(collected)

            messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                              {"role": "user", "content": f"Context:\n{build_context(used)}\n\nQuestion: {query}"}]
            with timed(self.metrics, "llm", agentic=True):
                reply, steps = await run_tool_loop(self.llm, messages, {"search_documents": search_tool}, [SEARCH_TOOL])
            used = collected
        else:
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Context:\n{build_context(used)}\n\nQuestion: {query}"}]
            with timed(self.metrics, "llm", agentic=False):
                reply = await self.llm.chat(messages)
        text, _ = redact_pii(reply.content)
        grounded = check_grounding(text, used)
        if not grounded:
            self.metrics.ungrounded.inc()
        numbers = sorted({n for n in cited(text) if 1 <= n <= len(used)})
        return AnswerResponse(answer=text, citations=[Citation(n=n, chunk_id=used[n - 1].chunk_id, source=used[n - 1].source) for n in numbers],
                              flagged_chunks=screened.flagged, grounded=grounded, steps=steps)
