"""Offline evaluation of the whole pipeline (parse -> chunk -> embed -> pgvector -> search -> rerank -> answer).

Benchmark: Python standard-library docstrings. Query = first sentence, relevant document = the rest of that docstring,
stored as a Markdown, HTML or PDF file (1/3 each) so that parsing is part of what is measured."""
from __future__ import annotations

import io
import json
import math
import random
import textwrap
import time
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .db import Store
from .embeddings import HashingEmbedder
from .llm import ExtractiveStubLLM
from .models import SearchMode
from .service import RagService

DATA = Path(__file__).resolve().parents[2] / "data" / "stdlib_docstrings.jsonl"


def load_benchmark(limit: int | None = None, seed: int = 7) -> list[dict[str, str]]:
    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    items = []
    import re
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


async def run(n_docs: int = 1200, n_queries: int = 400, answer_queries: int = 150) -> dict[str, Any]:
    cfg = Settings(embed_dim=256, chunk_tokens=120, chunk_overlap=20)
    emb = HashingEmbedder(cfg.embed_dim)
    store = await Store.open(cfg.dsn, cfg.embed_dim)
    try:
        await store.reset()
        svc = RagService(store, emb, ExtractiveStubLLM(), cfg)
        items = load_benchmark(n_docs)
        t0 = time.perf_counter()
        kinds = ["md", "html", "pdf"]
        for i, it in enumerate(items):
            fname, data = render(it, kinds[i % 3])
            it["source"] = fname
            await svc.ingest_file(fname, data)
        ingest_s = time.perf_counter() - t0
        stats = await store.stats()
        queries = items[:n_queries]
        configs: list[tuple[str, SearchMode, bool]] = [("vector (hashing embeddings)", "vector", False), ("full-text (tsvector, OR query)", "fts", False),
                                                       ("hybrid RRF", "hybrid", False), ("hybrid RRF + rerank", "hybrid", True)]
        table = []
        for label, mode, rerank in configs:
            nd, rr, lat = [], [], []
            hit: dict[int, list[float]] = {1: [], 5: [], 10: []}
            for q in queries:
                t = time.perf_counter()
                hits = await svc.retrieve(q["query"], mode, 30, rerank)
                lat.append((time.perf_counter() - t) * 1000)
                seen: list[str] = []
                for h in hits:
                    if h.source not in seen:
                        seen.append(h.source)
                rank = seen.index(q["source"]) + 1 if q["source"] in seen else None
                nd.append(_ndcg(rank)); rr.append(1 / rank if rank else 0.0)
                for k in hit:
                    hit[k].append(1.0 if rank and rank <= k else 0.0)
            m, lo, hi = _ci(nd)
            table.append({"method": label, "ndcg@10": m, "ndcg_ci": [lo, hi], "recall@1": float(np.mean(hit[1])), "recall@5": float(np.mean(hit[5])),
                          "recall@10": float(np.mean(hit[10])), "mrr": float(np.mean(rr)),
                          "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95))})
        grounded = cited_gold = refused = 0
        sample = queries[:answer_queries]
        for q in sample:
            a = await svc.answer(q["query"])
            grounded += a.grounded
            refused += a.answer.startswith("I cannot")
            cited_gold += any(c.source == q["source"] for c in a.citations)
        return {"documents": stats["documents"], "chunks": stats["chunks"], "queries": len(queries), "ingest_seconds": ingest_s,
                "formats": {"md": sum(1 for i in range(len(items)) if i % 3 == 0), "html": sum(1 for i in range(len(items)) if i % 3 == 1),
                            "pdf": sum(1 for i in range(len(items)) if i % 3 == 2)},
                "retrieval": table,
                "answers": {"n": len(sample), "grounded_rate": grounded / len(sample), "cites_gold_source_rate": cited_gold / len(sample),
                            "refusal_rate": refused / len(sample)}}
    finally:
        await store.close()
