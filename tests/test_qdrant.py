"""Qdrant next to Postgres. Runs against a real Qdrant server; skipped when none is reachable."""
import asyncio
import os
import uuid

import httpx
import pytest
import pytest_asyncio
from conftest import DSN, needs_db
from qdrant_client import AsyncQdrantClient

from ragsvc.app import create_app
from ragsvc.chunking import Chunk
from ragsvc.config import Settings
from ragsvc.db import Store
from ragsvc.embeddings import HashingEmbedder
from ragsvc.qdrant_index import QdrantIndex

URL = os.environ.get("RAG_QDRANT_URL", "http://localhost:6333")


def _qdrant_up() -> bool:
    try:
        return httpx.get(f"{URL}/readyz", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = [needs_db, pytest.mark.skipif(not _qdrant_up(), reason="Qdrant not reachable (set RAG_QDRANT_URL)")]
EMB = HashingEmbedder(256)


async def put(store: Store, source: str, *texts: str) -> None:
    chunks = [Chunk(ord=i, text=t, heading=None, page=None, ntok=len(t.split())) for i, t in enumerate(texts)]
    await store.ingest(source, source, " ".join(texts).encode(), chunks, await EMB.embed(list(texts)))


async def vec(text: str) -> list[float]:
    return (await EMB.embed([text]))[0]


async def drain(index: QdrantIndex) -> int:
    total = 0
    while n := await index.sync():
        total += n
    return total


@pytest_asyncio.fixture
async def index():
    store = await Store.open(DSN, 256)
    client = AsyncQdrantClient(url=URL)
    ix = QdrantIndex(store, client, f"test_{uuid.uuid4().hex}")
    await store.reset()
    async with store.conn() as c:
        await c.execute("DROP TABLE IF EXISTS vector_outbox CASCADE")
    await ix.setup()
    yield ix
    await client.delete_collection(ix.collection)
    async with store.conn() as c:                       # other tests run without the outbox
        await c.execute("DROP TRIGGER chunks_outbox_ins ON chunks; DROP TRIGGER chunks_outbox_del ON chunks; DROP TABLE vector_outbox")
    await client.close()
    await store.close()


async def points(ix: QdrantIndex) -> set[int]:
    return {int(p.id) for p in (await ix.client.scroll(ix.collection, limit=1000))[0]}


async def chunk_ids(ix: QdrantIndex) -> set[int]:
    async with ix.store.conn() as c:
        return {r["id"] for r in await (await c.execute("SELECT id FROM chunks")).fetchall()}


async def test_create_replace_and_delete_reach_qdrant(index):
    await put(index.store, "a.md", "the cat sleeps", "the dog barks")
    await put(index.store, "b.md", "a train to Warsaw")
    assert await drain(index) == 2
    assert await points(index) == await chunk_ids(index) and len(await points(index)) == 3

    await put(index.store, "a.md", "the parrot talks")
    await index.store.delete("b.md")
    await drain(index)
    assert await points(index) == await chunk_ids(index) and len(await points(index)) == 1
    assert [h.content for h in await index.search(await vec("parrot talks"), 5)] == ["the parrot talks"]


async def test_same_scores_as_in_postgres(index):
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
    for i in range(60):
        await put(index.store, f"{i}.md", " ".join(words[(i * k) % 10] for k in range(1, 8)) + f" n{i}")
    await drain(index)
    q = await vec("alpha gamma theta n7")
    ours = await index.search(q, 10)
    theirs = {h.chunk_id: h.score for h in await index.store.search_vector(q, 60)}
    assert [h.score for h in ours] == pytest.approx([theirs[h.chunk_id] for h in ours], abs=1e-5)
    assert [h.score for h in ours] == pytest.approx(sorted(theirs.values(), reverse=True)[:10], abs=1e-5)


async def test_deleted_text_is_not_returned_even_before_the_sync(index):
    await put(index.store, "secret.md", "the secret plan")
    await drain(index)
    await index.store.delete("secret.md")
    assert await points(index)                                     # Qdrant still has it
    assert await index.search(await vec("secret plan"), 5) == []   # the caller does not get it


async def test_crash_in_the_middle_is_repaired_by_the_next_run(index, monkeypatch):
    await put(index.store, "a.md", "old text")
    await drain(index)
    await put(index.store, "a.md", "new text")

    async def down(*args, **kwargs):
        raise ConnectionError("Qdrant went away")

    with monkeypatch.context() as m:
        m.setattr(index.client, "delete", down)                    # new points are written, old ones not removed yet
        with pytest.raises(ConnectionError):
            await index.sync()
    assert await points(index) > await chunk_ids(index)
    assert await index.sync() == 1                                 # the outbox row was kept
    assert await points(index) == await chunk_ids(index)


async def test_change_during_a_sync_is_not_lost(index, monkeypatch):
    await put(index.store, "a.md", "first")
    replace = index._replace

    async def slow(document_id, pts):
        monkeypatch.setattr(index, "_replace", replace)
        await put(index.store, "a.md", "second")                   # committed while this sync is running
        await replace(document_id, pts)

    monkeypatch.setattr(index, "_replace", slow)
    await index.sync()
    await drain(index)
    assert [h.content for h in await index.search(await vec("second"), 5)] == ["second"]
    assert await points(index) == await chunk_ids(index)


async def test_parallel_syncs_and_writers_end_in_the_same_state(index):
    async def writer(n: int) -> None:
        for i in range(8):
            await put(index.store, f"{n}.md", *[f"writer {n} version {i} part {j}" for j in range(i % 3 + 1)])

    await asyncio.gather(*(writer(n) for n in range(4)), *(index.sync() for _ in range(4)))
    await drain(index)
    assert await points(index) == await chunk_ids(index)


async def test_search_in_chosen_documents_only(index):
    for name in ("a.md", "b.md", "c.md"):
        await put(index.store, name, f"invoice total {name[0]}")
    await drain(index)
    q = await vec("invoice total")
    assert {h.source for h in await index.search(q, 10, sources=["a.md", "c.md"])} == {"a.md", "c.md"}
    assert await index.search(q, 10, sources=[]) == []


async def test_new_collection_is_filled_from_an_existing_database(index):
    await put(index.store, "a.md", "written long ago")
    await drain(index)
    second = QdrantIndex(index.store, index.client, index.collection + "_new")
    await second.setup()
    try:
        await drain(second)
        assert await points(second) == await chunk_ids(index)
    finally:
        await index.client.delete_collection(second.collection)


async def test_collection_with_another_vector_size_is_refused(index):
    index.store.dim = 128
    with pytest.raises(RuntimeError, match="256-dimensional"):
        await index.setup()


async def test_the_api_works_on_qdrant(index, monkeypatch):
    monkeypatch.setattr(QdrantIndex.__init__, "__defaults__", (index.collection,))
    app = create_app(Settings(dsn=DSN, embed_dim=256, vector_backend="qdrant", qdrant_url=URL, qdrant_sync_seconds=0.05))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            assert (await http.post("/documents", files={"file": ("leave.md", b"# Leave\n\nEmployees have 26 days of leave.")})).status_code == 201
            for _ in range(100):
                hits = (await http.post("/search", json={"query": "days of leave", "mode": "vector"})).json()["hits"]
                if hits:
                    break
                await asyncio.sleep(0.05)
            assert "26 days" in hits[0]["content"]
