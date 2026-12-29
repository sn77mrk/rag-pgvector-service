"""Second-stage reranking of candidate chunks."""
from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Callable, Iterable
from typing import Protocol, Sequence

from .models import Hit

_W = re.compile(r"[a-z0-9]{2,}")
_STOP = frozenset("the a an of to in is it and or for on with as by be this that from are was were not can may".split())


def _terms(text: str) -> list[str]:
    return [w for w in _W.findall(text.lower()) if w not in _STOP]


class Reranker(Protocol):
    async def rerank(self, query: str, hits: Sequence[Hit], top_k: int) -> list[Hit]: ...


class CoverageReranker:
    """Cheap lexical reranker (no model): IDF-weighted query-term coverage inside the candidate set,
    plus a bonus when the matched terms sit close together, mixed with the first-stage score by rank.

    On top of BM25 it brings no measurable gain (BM25 already knows the IDF of the whole corpus), so the default
    weights are light. It did help over ts_rank_cd, with 0.6 / 0.2 / 0.2."""

    def __init__(self, w_cover: float = 0.2, w_prox: float = 0.0, w_first: float = 0.8):
        self.w = (w_cover, w_prox, w_first)

    async def rerank(self, query: str, hits: Sequence[Hit], top_k: int) -> list[Hit]:
        q = list(dict.fromkeys(_terms(query)))
        if not hits or not q:
            return list(hits)[:top_k]
        toks = [_terms(h.content) for h in hits]
        n = len(hits)
        df = {t: sum(1 for ts in toks if t in ts) for t in q}
        idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q}
        total = sum(idf.values()) or 1.0
        scored = []
        for rank, (h, ts) in enumerate(zip(hits, toks)):
            present = {t for t in q if t in ts}
            cover = sum(idf[t] for t in present) / total
            prox = 0.0
            if len(present) >= 2:
                pos = sorted(i for i, t in enumerate(ts) if t in present)
                best = min(pos[j + len(present) - 1] - pos[j] + 1 for j in range(len(pos) - len(present) + 1)) if len(pos) >= len(present) else len(ts)
                prox = len(present) / max(best, len(present))
            first = 1.0 / (1 + rank)
            scored.append((self.w[0] * cover + self.w[1] * prox + self.w[2] * first, rank, h))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [h.model_copy(update={"score": s}) for s, _, h in scored[:top_k]]


class CrossEncoderReranker:
    """A small transformer that reads the question and one passage together and scores the pair (ONNX, runs on a CPU).
    Needs `pip install fastembed`; the model is downloaded at the first start. `score` can be replaced in tests."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2", score: Callable[[str, list[str]], Iterable[float]] | None = None):
        if score is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            score = TextCrossEncoder(model).rerank
        self._score = score

    async def rerank(self, query: str, hits: Sequence[Hit], top_k: int) -> list[Hit]:
        if not hits:
            return []
        texts = [h.content for h in hits]
        scores = await asyncio.to_thread(lambda: [float(s) for s in self._score(query, texts)])      # CPU work: not on the event loop
        order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))[:top_k]
        return [hits[i].model_copy(update={"score": scores[i]}) for i in order]
