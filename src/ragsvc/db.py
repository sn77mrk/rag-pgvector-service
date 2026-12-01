"""Postgres + pgvector storage: schema, idempotent ingest, vector / full-text / hybrid search."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from .chunking import Chunk
from .models import Hit, IngestResult

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY, source TEXT UNIQUE NOT NULL, title TEXT, sha256 TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY, document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord INT NOT NULL, heading TEXT, page INT, content TEXT NOT NULL, ntok INT NOT NULL,
    embedding vector({dim}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (document_id, ord);
"""

_WORD = re.compile(r"[A-Za-z0-9]{2,}")


def or_tsquery(text: str) -> str:
    """Natural-language question -> 'a | b | c' (sanitised: only alphanumerics reach to_tsquery)."""
    words = list(dict.fromkeys(w.lower() for w in _WORD.findall(text)))
    return " | ".join(words[:40])


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    acc: dict[int, float] = defaultdict(float)
    for r in rankings:
        for rank, cid in enumerate(r, 1):
            acc[cid] += 1.0 / (k + rank)
    return sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))


class Store:
    def __init__(self, pool: AsyncConnectionPool[psycopg.AsyncConnection[DictRow]], dim: int):
        self.pool, self.dim = pool, dim

    @classmethod
    async def open(cls, dsn: str, dim: int, min_size: int = 1, max_size: int = 8) -> "Store":
        async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
            await conn.execute(SCHEMA.format(dim=dim))      # the extension must exist before types are registered
            cur = await conn.execute("SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'")
            row = await cur.fetchone()
            if row and row[0] != dim:
                raise RuntimeError(f"database holds vector({row[0]}) embeddings but the embedder produces {dim}: "
                                   "use a fresh database or migrate (re-embed) before changing the model")

        async def configure(conn: psycopg.AsyncConnection[DictRow]) -> None:
            await register_vector_async(conn)

        pool: AsyncConnectionPool[psycopg.AsyncConnection[DictRow]] = AsyncConnectionPool(dsn, min_size=min_size, max_size=max_size, open=False, configure=configure,
                                   kwargs={"row_factory": dict_row})
        await pool.open(wait=True)
        return cls(pool, dim)

    async def close(self) -> None:
        await self.pool.close()

    @asynccontextmanager
    async def conn(self) -> AsyncIterator[psycopg.AsyncConnection[DictRow]]:
        async with self.pool.connection() as c:
            yield c

    async def reset(self) -> None:
        async with self.conn() as c:
            await c.execute("TRUNCATE chunks, documents RESTART IDENTITY CASCADE")

    # ---- ingest -----------------------------------------------------------------------------
    async def ingest(self, source: str, title: str | None, raw: bytes, chunks: list[Chunk],
                     vectors: list[list[float]]) -> IngestResult:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        if any(len(v) != self.dim for v in vectors):
            raise ValueError(f"embedding dimension must be {self.dim}")
        sha = hashlib.sha256(raw).hexdigest()
        async with self.conn() as c:
            async with c.transaction():
                cur = await c.execute("SELECT id, sha256 FROM documents WHERE source = %s FOR UPDATE", (source,))
                row = await cur.fetchone()
                if row and row["sha256"] == sha:
                    n = await (await c.execute("SELECT count(*) AS n FROM chunks WHERE document_id = %s", (row["id"],))).fetchone()
                    return IngestResult(source=source, document_id=row["id"], chunks=n["n"] if n else 0, status="unchanged")
                if row:
                    await c.execute("DELETE FROM chunks WHERE document_id = %s", (row["id"],))
                    await c.execute("UPDATE documents SET sha256 = %s, title = %s WHERE id = %s", (sha, title, row["id"]))
                    doc_id, status = row["id"], "updated"
                else:
                    r2 = await (await c.execute("INSERT INTO documents (source, title, sha256) VALUES (%s, %s, %s) RETURNING id",
                                                (source, title, sha))).fetchone()
                    assert r2 is not None
                    doc_id, status = r2["id"], "created"
                async with c.cursor() as cur2:
                    await cur2.executemany(
                        "INSERT INTO chunks (document_id, ord, heading, page, content, ntok, embedding) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                        [(doc_id, ch.ord, ch.heading, ch.page, ch.text, ch.ntok, v) for ch, v in zip(chunks, vectors)])
        return IngestResult(source=source, document_id=doc_id, chunks=len(chunks), status=status)

    async def delete(self, source: str) -> bool:
        async with self.conn() as c:
            cur = await c.execute("DELETE FROM documents WHERE source = %s", (source,))
            return cur.rowcount > 0

    async def stats(self) -> dict[str, int]:
        async with self.conn() as c:
            r = await (await c.execute("SELECT (SELECT count(*) FROM documents) AS documents, (SELECT count(*) FROM chunks) AS chunks")).fetchone()
        assert r is not None
        return {"documents": int(r["documents"]), "chunks": int(r["chunks"])}

    # ---- search -----------------------------------------------------------------------------
    _COLS = "c.id AS chunk_id, c.document_id, d.source, c.heading, c.page, c.content"

    async def search_vector(self, qvec: list[float], k: int) -> list[Hit]:
        async with self.conn() as c:
            cur = await c.execute(
                f"SELECT {self._COLS}, 1 - (c.embedding <=> %s) AS score FROM chunks c JOIN documents d ON d.id = c.document_id "
                "ORDER BY c.embedding <=> %s LIMIT %s", (Vector(qvec), Vector(qvec), k))
            return [Hit(**r) for r in await cur.fetchall()]

    async def search_fts(self, query: str, k: int) -> list[Hit]:
        q = or_tsquery(query)
        if not q:
            return []
        async with self.conn() as c:
            cur = await c.execute(
                f"SELECT {self._COLS}, ts_rank_cd(c.tsv, to_tsquery('english', %s), 32) AS score FROM chunks c "
                "JOIN documents d ON d.id = c.document_id WHERE c.tsv @@ to_tsquery('english', %s) "
                "ORDER BY score DESC, c.id LIMIT %s", (q, q, k))
            return [Hit(**r) for r in await cur.fetchall()]

    async def search_hybrid(self, query: str, qvec: list[float], k: int, depth: int = 40) -> list[Hit]:
        v = await self.search_vector(qvec, depth)
        f = await self.search_fts(query, depth)
        by_id = {h.chunk_id: h for h in v + f}
        fused = rrf([[h.chunk_id for h in v], [h.chunk_id for h in f]])[:k]
        return [by_id[cid].model_copy(update={"score": s}) for cid, s in fused]
