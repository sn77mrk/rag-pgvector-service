"""Run the evaluation and write results/report.json and results/REPORT.md. Needs Postgres with pgvector (RAG_DSN)."""
import asyncio, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragsvc.evaluation import run  # noqa: E402

quick = "--quick" in sys.argv
res = asyncio.run(run(200, 100, 50) if quick else run())
out = Path(__file__).resolve().parents[1] / "results"
out.mkdir(exist_ok=True)
(out / ("report_quick.json" if quick else "report.json")).write_text(json.dumps(res, indent=2))
L = ["# ragsvc evaluation", "",
     f"{res['documents']} documents ({res['formats']['md']} Markdown, {res['formats']['html']} HTML, {res['formats']['pdf']} PDF), {res['chunks']} chunks, "
     f"{res['queries']} queries; ingest {res['ingest_seconds']:.1f} s. Query = first sentence of a standard-library docstring, "
     "relevant document = the rest of that docstring (one relevant document per query).", "",
     "| method | NDCG@10 (95% CI) | Recall@1 | Recall@5 | Recall@10 | MRR | p50 ms | p95 ms |", "|---|---|---|---|---|---|---|---|"]
for r in res["retrieval"]:
    L.append(f"| {r['method']} | {r['ndcg@10']:.3f} ({r['ndcg_ci'][0]:.3f}-{r['ndcg_ci'][1]:.3f}) | {r['recall@1']:.3f} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['mrr']:.3f} | {r['latency_ms_p50']:.1f} | {r['latency_ms_p95']:.1f} |")
a = res["answers"]
L += ["", f"Answer endpoint with the extractive stub LLM ({a['n']} queries): grounded {a['grounded_rate']:.1%}, cites the gold source {a['cites_gold_source_rate']:.1%}, refuses {a['refusal_rate']:.1%}.", ""]
(out / ("REPORT_quick.md" if quick else "REPORT.md")).write_text("\n".join(L))
print("\n".join(L))
