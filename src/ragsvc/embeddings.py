"""Embedders. `HashingEmbedder` is a deterministic feature-hashing baseline that needs no model; `OpenAICompatEmbedder`
calls any OpenAI-compatible /embeddings endpoint (Ollama, vLLM, a hosted API)."""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Protocol, Sequence

import httpx

_WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int
    fusion_weight: float      # weight of the vector ranking in hybrid search (1 = equal to the keyword ranking)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...      # passages

    async def embed_query(self, text: str) -> list[float]: ...


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


class HashingEmbedder:
    """Signed feature hashing of word unigrams and bigrams (sublinear tf), L2-normalised.
    It only sees shared words, which BM25 scores better, so by default it does not vote in the fusion (see scripts/tune.py)."""

    fusion_weight = 0.0

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        words = _WORD.findall(text.lower())
        feats: dict[str, int] = {}
        for i, w in enumerate(words):
            if len(w) < 2:
                continue
            feats[w] = feats.get(w, 0) + 1
            if i + 1 < len(words):
                bg = f"{w}_{words[i + 1]}"
                feats[bg] = feats.get(bg, 0) + 1
        v = [0.0] * self.dim
        for f, c in feats.items():
            h = _h(f)
            v[h % self.dim] += (1 if (h >> 63) & 1 else -1) * (1 + math.log(c))
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v] if n else v

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class EmbeddingError(RuntimeError):
    pass


class OpenAICompatEmbedder:
    fusion_weight = 4.0       # chosen on development queries for four embedding models, see results/MODELS.md

    def __init__(self, base_url: str, model: str, api_key: str | None, dim: int,
                 client: httpx.AsyncClient | None = None, batch: int = 64, retries: int = 3,
                 query_prefix: str = "", document_prefix: str = "", timeout: float = 30):
        self.query_prefix, self.document_prefix = query_prefix, document_prefix
        self.dim, self.model, self.batch, self.retries = dim, model, batch, retries
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def _post(self, inputs: list[str]) -> list[list[float]]:
        for attempt in range(self.retries):
            r = await self._client.post("/embeddings", json={"model": self.model, "input": inputs}, headers=self._headers)
            if r.status_code in (429, 500, 502, 503) and attempt < self.retries - 1:
                await asyncio.sleep(0.05 * 2 ** attempt)
                continue
            if r.status_code != 200:
                raise EmbeddingError(f"embedding endpoint returned {r.status_code}")
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            vecs = [d["embedding"] for d in data]
            if len(vecs) != len(inputs) or any(len(v) != self.dim for v in vecs):
                raise EmbeddingError("unexpected embedding shape")
            return vecs
        raise EmbeddingError("retries exhausted")

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            out.extend(await self._post([self.document_prefix + t for t in texts[i : i + self.batch]]))
        return out

    async def embed_query(self, text: str) -> list[float]:
        return (await self._post([self.query_prefix + text]))[0]
