"""Optional vector search in Qdrant. Postgres stays the source of truth.

Writing to two databases can fail half way. So nothing writes to Qdrant during ingest: a trigger puts the id of every
changed document into `vector_outbox`, in the same transaction as the change. `sync()` then copies the current state of
those documents to Qdrant and clears their outbox rows. It can run again after a crash without harm.

Until `sync()` has run, new documents are missing from vector search. Deleted text is never returned: search gets only
ids from Qdrant and reads the text from Postgres."""
from __future__ import annotations

from typing import Sequence

from qdrant_client import AsyncQdrantClient, models

from .db import Store
from .models import Hit

OUTBOX = """
CREATE TABLE IF NOT EXISTS vector_outbox (id BIGSERIAL PRIMARY KEY, document_id BIGINT NOT NULL);
CREATE OR REPLACE FUNCTION outbox_changed() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
    INSERT INTO vector_outbox (document_id) SELECT DISTINCT document_id FROM changed; RETURN NULL; END $$;
CREATE OR REPLACE TRIGGER chunks_outbox_ins AFTER INSERT ON chunks REFERENCING NEW TABLE AS changed
    FOR EACH STATEMENT EXECUTE FUNCTION outbox_changed();
CREATE OR REPLACE TRIGGER chunks_outbox_del AFTER DELETE ON chunks REFERENCING OLD TABLE AS changed
    FOR EACH STATEMENT EXECUTE FUNCTION outbox_changed();
"""
_LOCK = 7_264_811          # advisory lock: one sync at a time, or an older snapshot could overwrite a newer one
_BATCH = 256


def _document(document_id: int) -> models.FieldCondition:
    return models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))


class QdrantIndex:
    def __init__(self, store: Store, client: AsyncQdrantClient, collection: str = "chunks"):
        self.store, self.client, self.collection = store, client, collection

    async def setup(self) -> None:
        """Create the collection and the outbox. A new collection is filled from what Postgres already has."""
        async with self.store.conn() as c:
            await c.execute(OUTBOX)
        if await self.client.collection_exists(self.collection):
            info = await self.client.get_collection(self.collection)
            size = getattr(info.config.params.vectors, "size", None)
            if size != self.store.dim:
                raise RuntimeError(f"collection {self.collection!r} holds {size}-dimensional vectors, the embedder produces {self.store.dim}")
            return
        async with self.store.conn() as c:            # before the collection exists: a crash in between only repeats this
            await c.execute("INSERT INTO vector_outbox (document_id) SELECT id FROM documents")
        await self.client.create_collection(
            self.collection, vectors_config=models.VectorParams(size=self.store.dim, distance=models.Distance.COSINE))
        await self.client.create_payload_index(self.collection, "document_id", models.PayloadSchemaType.INTEGER)
        await self.client.create_payload_index(self.collection, "source", models.PayloadSchemaType.KEYWORD)

    async def sync(self, limit: int = 100) -> int:
        """Copy up to `limit` changed documents to Qdrant. Returns how many; 0 means Qdrant is up to date."""
        async with self.store.conn() as c, c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
            rows = await (await c.execute(
                "SELECT document_id, array_agg(id) AS ids FROM vector_outbox GROUP BY document_id ORDER BY min(id) LIMIT %s",
                (limit,))).fetchall()
            for row in rows:
                chunks = await (await c.execute(
                    "SELECT c.id, c.embedding::real[] AS embedding, d.source FROM chunks c JOIN documents d ON d.id = c.document_id WHERE d.id = %s",
                    (row["document_id"],))).fetchall()
                await self._replace(row["document_id"], [
                    models.PointStruct(id=ch["id"], vector=ch["embedding"],
                                       payload={"document_id": row["document_id"], "source": ch["source"]}) for ch in chunks])
                # Only the rows read above: a change that arrived in the meantime keeps its own row.
                await c.execute("DELETE FROM vector_outbox WHERE id = ANY (%s)", (row["ids"],))
        return len(rows)

    async def _replace(self, document_id: int, points: list[models.PointStruct]) -> None:
        """New points first, then remove the old ones, so the document never disappears from search."""
        for i in range(0, len(points), _BATCH):
            await self.client.upsert(self.collection, points[i:i + _BATCH], wait=True)
        keep: list[models.Condition] = [models.HasIdCondition(has_id=[p.id for p in points])] if points else []
        await self.client.delete(self.collection, models.FilterSelector(
            filter=models.Filter(must=[_document(document_id)], must_not=keep)), wait=True)

    async def search(self, qvec: list[float], k: int, sources: Sequence[str] | None = None) -> list[Hit]:
        """Nearest chunks, optionally only from some documents. Text comes from Postgres, order from Qdrant."""
        only = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchAny(any=list(sources)))]) if sources is not None else None
        found = (await self.client.query_points(self.collection, query=qvec, limit=k, query_filter=only, with_payload=False)).points
        async with self.store.conn() as c:
            cur = await c.execute(f"SELECT {Store._COLS}, 0.0 AS score FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY (%s)",
                                  ([int(p.id) for p in found],))
            rows = {r["chunk_id"]: r for r in await cur.fetchall()}
        return [Hit(**{**rows[int(p.id)], "score": p.score}) for p in found if int(p.id) in rows]
