"""Draw results/retrieval.png from results/report.json and results/models/ (needs matplotlib)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[1] / "results"
base = {r["method"]: r for r in json.loads((out / "report.json").read_text())["retrieval"]}
none = json.loads((out / "models" / "retrieval-none.json").read_text())["methods"]
gemma = json.loads((out / "models" / "retrieval-embeddinggemma.json").read_text())["methods"]
rows = [("keywords: Postgres ts_rank_cd", base["ts_rank_cd (built-in ranking)"]), ("keywords: BM25 in SQL", none["BM25"]["docstrings"]),
        ("BM25 + cross-encoder", none["BM25 + cross-encoder"]["docstrings"]),
        ("BM25 + embeddinggemma", gemma["BM25 + vectors"]["docstrings"]), ("embeddinggemma alone", gemma["vectors"]["docstrings"])][::-1]
x = [r["ndcg@10"] for _, r in rows]
err = [[r["ndcg@10"] - r["ndcg_ci"][0] for _, r in rows], [r["ndcg_ci"][1] - r["ndcg@10"] for _, r in rows]]
fig, ax = plt.subplots(figsize=(8, 3), dpi=150)
ax.barh([n for n, _ in rows], x, height=0.55, xerr=err, error_kw={"ecolor": "#52514e", "elinewidth": 1.2},
        color=["#2a78d6" if "gemma" in n else "#b9c4d0" for n, _ in rows])
for i, (_, r) in enumerate(rows):
    ax.text(r["ndcg_ci"][1] + 0.01, i, f"{r['ndcg@10']:.2f}", va="center", color="#0b0b0b", fontsize=9)
ax.set_xlim(0, 0.85)
ax.set_xlabel("NDCG@10, 400 queries, 95% interval")
ax.set_title("BM25 doubles keyword search (+0.27); a learned embedding model adds another 0.20", loc="left", fontsize=10.5)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(out / "retrieval.png")
