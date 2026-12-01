import os

import httpx
import psycopg
import pytest
import pytest_asyncio

from ragsvc.app import create_app
from ragsvc.config import Settings

DSN = os.environ.get("RAG_DSN", "postgresql://postgres:postgres@localhost:5432/ragtest")


def _db_up() -> bool:
    try:
        psycopg.connect(DSN, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


needs_db = pytest.mark.skipif(not _db_up(), reason="Postgres with pgvector not reachable (set RAG_DSN)")


@pytest.fixture
def settings() -> Settings:
    return Settings(dsn=DSN, embed_dim=256, chunk_tokens=60, chunk_overlap=10)


@pytest_asyncio.fixture
async def client(settings):
    """ASGI client with the real app lifespan (pool + schema) against a clean database."""
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        await app.state.service.store.reset()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            c.app = app  # type: ignore[attr-defined]
            yield c
