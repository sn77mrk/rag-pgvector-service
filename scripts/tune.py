"""Choose the fusion weight and the reranker weights on development queries that the evaluation does not use.

The evaluation (scripts/run_eval.py) takes queries 0-399 of the shuffled benchmark; this script takes 400-799.
Needs Postgres with pgvector (RAG_DSN). Writes results/TUNING.md."""
import asyncio
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragsvc.evaluation import N_QUERIES, build_index, score_ranking  # noqa: E402
from ragsvc.rerank import CoverageReranker  # noqa: E402

DEPTH = 40


async def main() -> None:
    svc, items, _, _ = await build_index(1200)
    try:
        dev = items[N_QUERIES : 2 * N_QUERIES]
        vec = [(await svc.embedder.embed([q["query"]]))[0] for q in dev]
        lines = ["# Tuning", "", f"{len(dev)} development queries (not used in REPORT.md), 1,200 documents. NDCG@10.", "",
                 "## Weight of the hashing-vector ranking in the fusion", "", "| weight | NDCG@10 |", "|---|---|"]
        best_w, best, cands = 0.0, -1.0, []
        for w in (0.0, 0.1, 0.25, 0.5, 1.0):
            hits = [await svc.store.search_hybrid(q["query"], v, DEPTH, DEPTH, "bm25", w) for q, v in zip(dev, vec)]
            s = score_ranking(hits, dev)["ndcg@10"]
            lines.append(f"| {w} | {s:.3f} |")
            if s > best:
                best_w, best, cands = w, s, hits
        lines += ["", f"Chosen: {best_w}.", "", "## Reranker weights (query-term coverage, proximity, first-stage rank)", "",
                  "| coverage | proximity | first stage | NDCG@10 |", "|---|---|---|---|", f"| no reranker | | | {best:.3f} |"]
        grid = []
        for cover, prox in itertools.product((0.0, 0.1, 0.2, 0.4, 0.6), (0.0, 0.1, 0.2)):
            first = round(1 - cover - prox, 2)
            rr = CoverageReranker(cover, prox, first)
            s = score_ranking([await rr.rerank(q["query"], h, DEPTH) for q, h in zip(dev, cands)], dev)["ndcg@10"]
            grid.append((s, cover, prox, first))
        for s, cover, prox, first in sorted(grid, reverse=True):
            lines.append(f"| {cover} | {prox} | {first} | {s:.3f} |")
        text = "\n".join(lines) + "\n"
        (Path(__file__).resolve().parents[1] / "results" / "TUNING.md").write_text(text)
        print(text)
    finally:
        await svc.store.close()


asyncio.run(main())
