"""Postgres + pgvector storage: schema, idempotent ingest, vector / full-text / BM25 / hybrid search.

BM25 needs corpus-wide statistics that Postgres does not keep: in how many chunks each lexeme occurs, how many
chunks there are and how long they are. Statement-level triggers keep them in two small tables (`lexemes`, `corpus`),
so they change in the same transaction as the chunks and one SQL query can score."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector_async
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from .chunking import Chunk
from .models import Hit, IngestResult

VectorSearch = Callable[[list[float], int], Awaitable[list[Hit]]]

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
CREATE OR REPLACE FUNCTION tsv_len(v tsvector) RETURNS int LANGUAGE sql IMMUTABLE PARALLEL SAFE AS
    $$ SELECT coalesce(sum(cardinality(positions)), 0)::int FROM unnest(v) $$;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS dl INT GENERATED ALWAYS AS (tsv_len(to_tsvector('english', content))) STORED;
CREATE TABLE IF NOT EXISTS lexemes (lexeme TEXT PRIMARY KEY, df BIGINT NOT NULL);
CREATE TABLE IF NOT EXISTS corpus (one BOOL PRIMARY KEY DEFAULT true CHECK (one), n BIGINT NOT NULL, total_len BIGINT NOT NULL);
INSERT INTO corpus (n, total_len) VALUES (0, 0) ON CONFLICT DO NOTHING;

-- `corpus` is updated first: its single row acts as a lock, so concurrent writers cannot deadlock on `lexemes`.
CREATE OR REPLACE FUNCTION bm25_added() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
    UPDATE corpus SET n = n + (SELECT count(*) FROM added), total_len = total_len + (SELECT coalesce(sum(a.dl), 0) FROM added a);
    INSERT INTO lexemes AS l (lexeme, df) SELECT t.lexeme, count(*) FROM added a, unnest(a.tsv) t GROUP BY t.lexeme
        ON CONFLICT (lexeme) DO UPDATE SET df = l.df + excluded.df;
    RETURN NULL; END $$;
CREATE OR REPLACE FUNCTION bm25_removed() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
    UPDATE corpus SET n = n - (SELECT count(*) FROM removed), total_len = total_len - (SELECT coalesce(sum(r.dl), 0) FROM removed r);
    UPDATE lexemes l SET df = l.df - g.c FROM (SELECT t.lexeme, count(*) AS c FROM removed r, unnest(r.tsv) t GROUP BY t.lexeme) g
        WHERE l.lexeme = g.lexeme;
    DELETE FROM lexemes l USING (SELECT DISTINCT t.lexeme FROM removed r, unnest(r.tsv) t) g WHERE l.lexeme = g.lexeme AND l.df <= 0;
    RETURN NULL; END $$;
CREATE OR REPLACE FUNCTION bm25_rebuild() RETURNS void LANGUAGE sql AS $$
    DELETE FROM lexemes;
    INSERT INTO lexemes SELECT t.lexeme, count(*) FROM chunks c, unnest(c.tsv) t GROUP BY t.lexeme;
    UPDATE corpus SET n = (SELECT count(*) FROM chunks), total_len = (SELECT coalesce(sum(dl), 0) FROM chunks) $$;
CREATE OR REPLACE FUNCTION bm25_emptied() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN PERFORM bm25_rebuild(); RETURN NULL; END $$;
CREATE OR REPLACE TRIGGER chunks_bm25_ins AFTER INSERT ON chunks REFERENCING NEW TABLE AS added
    FOR EACH STATEMENT EXECUTE FUNCTION bm25_added();
CREATE OR REPLACE TRIGGER chunks_bm25_del AFTER DELETE ON chunks REFERENCING OLD TABLE AS removed
    FOR EACH STATEMENT EXECUTE FUNCTION bm25_removed();
CREATE OR REPLACE TRIGGER chunks_bm25_upd_old AFTER UPDATE ON chunks REFERENCING OLD TABLE AS removed
    FOR EACH STATEMENT EXECUTE FUNCTION bm25_removed();
CREATE OR REPLACE TRIGGER chunks_bm25_upd_new AFTER UPDATE ON chunks REFERENCING NEW TABLE AS added
    FOR EACH STATEMENT EXECUTE FUNCTION bm25_added();
CREATE OR REPLACE TRIGGER chunks_bm25_trunc AFTER TRUNCATE ON chunks FOR EACH STATEMENT EXECUTE FUNCTION bm25_emptied();
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (document_id, ord);
"""

_WORD = re.compile(r"[A-Za-z0-9]{2,}")


def or_tsquery(text: str) -> str:
    """Natural-language question -> 'a | b | c' (sanitised: only alphanumerics reach to_tsquery)."""
    words = list(dict.fromkeys(w.lower() for w in _WORD.findall(text)))
    return " | ".join(words[:40])


def rrf(rankings: Sequence[Sequence[int]], k: int = 60, weights: Sequence[float] | None = None) -> list[tuple[int, float]]:
    """Reciprocal rank fusion. A ranking with weight 0 only fills places the others leave empty."""
    acc: dict[int, float] = defaultdict(float)
    for r, w in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        for rank, cid in enumerate(r, 1):
            acc[cid] += w / (k + rank)
    return sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))


class Store:
    def __init__(self, pool: AsyncConnectionPool[psycopg.AsyncConnection[DictRow]], dim: int):
        self.pool, self.dim = pool, dim

    @classmethod
    async def open(cls, dsn: str, dim: int, min_size: int = 1, max_size: int = 8) -> "Store":
        async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
            await conn.execute(SCHEMA.replace("{dim}", str(dim)))      # the extension must exist before types are registered
            cur = await conn.execute("SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'")
            row = await cur.fetchone()
            if row and row[0] != dim:
                raise RuntimeError(f"database holds vector({row[0]}) embeddings but the embedder produces {dim}: "
                                   "use a fresh database or migrate (re-embed) before changing the model")
            # a database created before BM25 was added has chunks but no statistics yet
            await conn.execute("SELECT bm25_rebuild() FROM corpus WHERE n <> (SELECT count(*) FROM chunks)")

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

    async def search_bm25(self, query: str, k: int, k1: float = 1.2, b: float = 0.75) -> list[Hit]:
        """Okapi BM25 over the full-text lexemes, in one query. The GIN index finds candidates, then every matching
        lexeme adds idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))."""
        q = or_tsquery(query)
        if not q:
            return []
        async with self.conn() as c:
            cur = await c.execute(
                f"""WITH q AS (
                        SELECT l.lexeme, ln(1 + (s.n - l.df + 0.5) / (l.df + 0.5)) AS idf
                        FROM lexemes l, corpus s
                        WHERE l.lexeme = ANY (tsvector_to_array(to_tsvector('english', %(text)s)))),
                    scored AS (
                        SELECT c.id, sum(q.idf * t.tf * (%(k1)s + 1) / (t.tf + %(k1)s * (1 - %(b)s + %(b)s * c.dl * s.n / s.total_len))) AS score
                        FROM chunks c CROSS JOIN corpus s
                        CROSS JOIN LATERAL (SELECT u.lexeme, cardinality(u.positions)::float8 AS tf FROM unnest(c.tsv) u) t
                        JOIN q ON q.lexeme = t.lexeme
                        WHERE c.tsv @@ to_tsquery('english', %(q)s)
                        GROUP BY c.id ORDER BY score DESC, c.id LIMIT %(k)s)
                    SELECT {self._COLS}, x.score FROM scored x JOIN chunks c ON c.id = x.id JOIN documents d ON d.id = c.document_id
                    ORDER BY x.score DESC, c.id""",
                {"text": q.replace(" | ", " "), "q": q, "k": k, "k1": k1, "b": b})
            return [Hit(**r) for r in await cur.fetchall()]

    async def search_lexical(self, query: str, k: int, method: str = "bm25") -> list[Hit]:
        return await (self.search_bm25(query, k) if method == "bm25" else self.search_fts(query, k))

    async def search_hybrid(self, query: str, qvec: list[float], k: int, depth: int = 40, lexical: str = "bm25",
                            vector_weight: float = 1.0, vector_search: VectorSearch | None = None) -> list[Hit]:
        v = await (vector_search or self.search_vector)(qvec, depth)
        f = await self.search_lexical(query, depth, lexical)
        by_id = {h.chunk_id: h for h in v + f}
        fused = rrf([[h.chunk_id for h in v], [h.chunk_id for h in f]], weights=[vector_weight, 1.0])[:k]
        return [by_id[cid].model_copy(update={"score": s}) for cid, s in fused]
