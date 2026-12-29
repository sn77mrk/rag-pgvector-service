"""pgvector and Qdrant on the same vectors: recall and time, with and without a filter.

30,000 vectors of 256 dimensions in 300 clusters, 200 queries, one query at a time. Every vector belongs to a tenant.
A filtered query searches one tenant that owns 10% or 1% of the data. Truth is an exact search in NumPy.
Both use HNSW with m=16, ef_construct=100, ef_search=100.

    RAG_DSN=... RAG_QDRANT_URL=... python scripts/compare_vector_backends.py > results/BACKENDS.md
"""
from __future__ import annotations

import os
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from qdrant_client import QdrantClient, models

DSN = os.environ.get("RAG_DSN", "postgresql://postgres:postgres@localhost:5432/ragtest")
URL = os.environ.get("RAG_QDRANT_URL", "http://localhost:6333")
N, DIM, QUERIES, K = int(os.environ.get("N", 30_000)), 256, 200, 10
NAME = "backend_benchmark"
rng = np.random.default_rng(7)


def unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


centres = unit(rng.normal(size=(300, DIM)))
data = unit(centres[rng.integers(300, size=N)] + 0.9 * unit(rng.normal(size=(N, DIM))))
queries = unit(centres[rng.integers(300, size=QUERIES)] + 0.9 * unit(rng.normal(size=(QUERIES, DIM))))
# tenant 0 owns 10% of the vectors, tenant 1 owns 1%, the rest belongs to tenant 2
tenants = rng.choice(3, size=N, p=[0.10, 0.01, 0.89])


def truth(tenant: int | None) -> list[set[int]]:
    ids = np.arange(N) if tenant is None else np.flatnonzero(tenants == tenant)
    return [set(ids[np.argsort(-(data[ids] @ q))[:K]].tolist()) for q in queries]


def measure(search, tenant: int | None) -> tuple[float, float, float, float]:
    expected = truth(tenant)
    for q in queries[:20]:
        search(q, tenant)
    recall, returned, ms = [], [], []
    for q, exp in zip(queries, expected):
        start = time.perf_counter()
        got = search(q, tenant)
        ms.append((time.perf_counter() - start) * 1000)
        recall.append(len(exp & set(got)) / K)
        returned.append(len(got))
    return float(np.mean(recall)), float(np.mean(returned)), float(np.percentile(ms, 50)), float(np.percentile(ms, 95))


conn = psycopg.connect(DSN, autocommit=True)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)
conn.execute(f"DROP TABLE IF EXISTS {NAME}")
conn.execute(f"CREATE TABLE {NAME} (id int PRIMARY KEY, tenant int NOT NULL, embedding vector({DIM}) NOT NULL)")
with conn.cursor().copy(f"COPY {NAME} FROM STDIN") as copy:
    for i in range(N):
        copy.write_row((i, int(tenants[i]), "[" + ",".join(map(str, data[i].tolist())) + "]"))
start = time.perf_counter()
conn.execute(f"CREATE INDEX ON {NAME} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 100)")
pg_build = time.perf_counter() - start
conn.execute(f"CREATE INDEX ON {NAME} (tenant)")
conn.execute(f"ANALYZE {NAME}")
conn.execute("SET hnsw.ef_search = 100")
version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
has_iterative_scan = tuple(map(int, version.split(".")[:2])) >= (0, 8)


def pg_search(q: np.ndarray, tenant: int | None) -> list[int]:
    where = "" if tenant is None else f"WHERE tenant = {tenant}"
    return [r[0] for r in conn.execute(f"SELECT id FROM {NAME} {where} ORDER BY embedding <=> %s LIMIT {K}", (q,))]


def plan(tenant: int) -> str:
    rows = conn.execute(f"EXPLAIN SELECT id FROM {NAME} WHERE tenant = {tenant} ORDER BY embedding <=> %s LIMIT {K}", (queries[0],))
    return "HNSW index" if "embedding" in "".join(r[0] for r in rows if "Index Scan" in r[0]) else "exact, over the tenant's rows"


client = QdrantClient(url=URL, timeout=120)
client.delete_collection(NAME)
client.create_collection(NAME, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
                         hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
                         optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000))
client.create_payload_index(NAME, "tenant", models.PayloadSchemaType.INTEGER)
start = time.perf_counter()
for i in range(0, N, 500):
    client.upsert(NAME, models.Batch(ids=list(range(i, min(i + 500, N))), vectors=data[i:i + 500].tolist(),
                                     payloads=[{"tenant": int(t)} for t in tenants[i:i + 500]]), wait=True)
while (info := client.get_collection(NAME)).status != models.CollectionStatus.GREEN or (info.indexed_vectors_count or 0) < N * 0.9:
    if time.perf_counter() - start > 600:
        raise SystemExit("Qdrant did not finish indexing")
    time.sleep(0.5)
qd_build = time.perf_counter() - start


def qdrant_search(q: np.ndarray, tenant: int | None) -> list[int]:
    only = None if tenant is None else models.Filter(must=[models.FieldCondition(key="tenant", match=models.MatchValue(value=tenant))])
    found = client.query_points(NAME, query=q.tolist(), limit=K, query_filter=only, with_payload=False,
                                search_params=models.SearchParams(hnsw_ef=100))
    return [int(p.id) for p in found.points]


cases = [("no filter", None), ("filter, 10% of the data", 0), ("filter, 1% of the data", 1)]
print(f"# pgvector {version} and Qdrant {client.info().version}\n")
print(f"{N:,} vectors, {DIM} dimensions, {QUERIES} queries one at a time, HNSW m=16, ef_construct=100, ef_search=100.\n")
print("| search | backend | recall@10 | results returned (of 10) | p50 ms | p95 ms |")
print("|---|---|---|---|---|---|")
for label, tenant in cases:
    backends = [("pgvector", pg_search, "off"), ("Qdrant", qdrant_search, "off")]
    if tenant is not None and has_iterative_scan:
        backends.insert(1, ("pgvector, iterative scan", pg_search, "strict_order"))
    for name, search, iterative in backends:
        if name.startswith("pgvector") and has_iterative_scan:
            conn.execute(f"SET hnsw.iterative_scan = {iterative}")
        r, n, p50, p95 = measure(search, tenant)
        print(f"| {label} | {name} | {r:.3f} | {n:.1f} | {p50:.1f} | {p95:.1f} |")
print(f"\nHow Postgres ran the filtered queries: 10% tenant: {plan(0)}; 1% tenant: {plan(1)}.")
print(f"Time until searchable with an index: pgvector {pg_build:.0f} s (index build only), Qdrant {qd_build:.0f} s (upload and index).")
conn.execute(f"DROP TABLE {NAME}")
client.delete_collection(NAME)
