"""Offline evaluation of the whole pipeline (parse -> chunk -> embed -> pgvector -> search -> rerank -> answer).

Benchmark: Python standard-library docstrings. Query = first sentence, relevant document = the rest of that docstring,
stored as a Markdown, HTML or PDF file (1/3 each) so that parsing is part of what is measured."""
from __future__ import annotations

import io
import json
import math
import random
import re
import textwrap
import time
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .db import Store
from .embeddings import Embedder, HashingEmbedder
from .llm import ExtractiveStubLLM
from .models import Hit, SearchMode
from .rerank import CoverageReranker, Reranker
from .service import RagService

N_QUERIES = 400          # evaluation queries; scripts/tune.py uses the next 400
DATA = Path(__file__).resolve().parents[2] / "data" / "stdlib_docstrings.jsonl"


def load_benchmark(limit: int | None = None, seed: int = 7) -> list[dict[str, str]]:
    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    items = []
    for r in rows:
        first, rest = re.split(r"(?<=[.!?])\s+", r["text"], maxsplit=1)
        if first.strip() in rest:
            continue
        items.append({"id": r["id"], "query": first.strip(), "body": rest.strip()})
    random.Random(seed).shuffle(items)
    return items[:limit] if limit else items


def render(item: dict[str, str], kind: str) -> tuple[str, bytes]:
    name, body = item["id"], item["body"]
    if kind == "md":
        return f"{name}.md", f"# {name}\n\n{body}\n".encode()
    if kind == "html":
        paras = "".join(f"<p>{escape(p)}</p>" for p in body.split("\n\n"))
        return f"{name}.html", f"<html><head><title>{escape(name)}</title></head><body><nav>docs menu</nav><h1>{escape(name)}</h1>{paras}</body></html>".encode()
    from reportlab.pdfgen import canvas  # type: ignore[import-untyped]
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 800
    for line in [x for p in body.split("\n") for x in (textwrap.wrap(p, 95) or [""])]:
        if y < 60:
            c.showPage(); y = 800
        c.drawString(40, y, line); y -= 14
    c.save()
    return f"{name}.pdf", buf.getvalue()


def _ndcg(rank: int | None) -> float:
    return 1 / math.log2(rank + 1) if rank and rank <= 10 else 0.0


def _ci(vals: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(vals)
    means = v[np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def score_ranking(results: list[list[Hit]], queries: list[dict[str, str]]) -> dict[str, Any]:
    """Document-level metrics: chunks of the same document count once, at their best position."""
    nd, rr = [], []
    hit: dict[int, list[float]] = {1: [], 5: [], 10: []}
    for hits, q in zip(results, queries, strict=True):
        seen = list(dict.fromkeys(h.source for h in hits))
        rank = seen.index(q["source"]) + 1 if q["source"] in seen else None
        nd.append(_ndcg(rank)); rr.append(1 / rank if rank else 0.0)
        for k in hit:
            hit[k].append(1.0 if rank and rank <= k else 0.0)
    m, lo, hi = _ci(nd)
    return {"per_query": nd, "ndcg@10": m, "ndcg_ci": [lo, hi], "recall@1": float(np.mean(hit[1])), "recall@5": float(np.mean(hit[5])),
            "recall@10": float(np.mean(hit[10])), "mrr": float(np.mean(rr))}


async def build_index(n_docs: int, embedder: Embedder | None = None,
                      dsn: str | None = None) -> tuple[RagService, list[dict[str, str]], float, list[str]]:
    emb = embedder or HashingEmbedder(256)
    cfg = Settings(embed_dim=emb.dim, chunk_tokens=120, chunk_overlap=20)
    store = await Store.open(dsn or cfg.dsn, cfg.embed_dim)
    await store.reset()
    svc = RagService(store, emb, ExtractiveStubLLM(), cfg)
    items = load_benchmark(n_docs)
    kinds = ["md", "html", "pdf"]
    t0 = time.perf_counter()
    for i, it in enumerate(items):
        fname, data = render(it, kinds[i % 3])
        it["source"] = fname
        await svc.ingest_file(fname, data)
    return svc, items, time.perf_counter() - t0, kinds


async def run(n_docs: int = 1200, n_queries: int = N_QUERIES, answer_queries: int = 150) -> dict[str, Any]:
    svc, items, ingest_s, kinds = await build_index(n_docs)
    try:
        stats = await svc.store.stats()
        queries = items[:n_queries]
        old = CoverageReranker(0.6, 0.2, 0.2)
        new = svc.reranker
        # label, mode, reranker (None = off), keyword stage, vector weight (None = the embedder's own)
        configs: list[tuple[str, SearchMode, Reranker | None, str, float | None]] = [
            ("vector (hashing embeddings)", "vector", None, "bm25", None),
            ("ts_rank_cd (built-in ranking)", "fts", None, "fts", None),
            ("ts_rank_cd + vectors + rerank (first release)", "hybrid", old, "fts", 1.0),
            ("BM25 in SQL", "bm25", None, "bm25", None),
            ("BM25 + vectors, equal weights", "hybrid", None, "bm25", 1.0),
            ("BM25 + rerank (default)", "hybrid", new, "bm25", None)]
        table = []
        for label, mode, reranker, lexical, weight in configs:
            svc.cfg = svc.cfg.model_copy(update={"lexical": lexical, "vector_weight": weight})
            svc.reranker = reranker or new
            results, lat = [], []
            for q in queries:
                t = time.perf_counter()
                results.append(await svc.retrieve(q["query"], mode, 30, reranker is not None))
                lat.append((time.perf_counter() - t) * 1000)
            scores = score_ranking(results, queries)
            del scores["per_query"]
            table.append({"method": label, **scores,
                          "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95))})
        grounded = cited_gold = refused = 0
        sample = queries[:answer_queries]
        for q in sample:
            a = await svc.answer(q["query"])
            grounded += a.grounded
            refused += a.answer.startswith("I cannot")
            cited_gold += any(c.source == q["source"] for c in a.citations)
        return {"documents": stats["documents"], "chunks": stats["chunks"], "queries": len(queries), "ingest_seconds": ingest_s,
                "formats": {k: sum(1 for i in range(len(items)) if kinds[i % 3] == k) for k in kinds},
                "retrieval": table,
                "answers": {"n": len(sample), "grounded_rate": grounded / len(sample), "cites_gold_source_rate": cited_gold / len(sample),
                            "refusal_rate": refused / len(sample)}}
    finally:
        await svc.store.close()
