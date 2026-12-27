"""Draw results/retrieval.png from results/report.json (needs matplotlib)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[1] / "results"
rows = json.loads((out / "report.json").read_text())["retrieval"][::-1]
x = [r["ndcg@10"] for r in rows]
err = [[r["ndcg@10"] - r["ndcg_ci"][0] for r in rows], [r["ndcg_ci"][1] - r["ndcg@10"] for r in rows]]
fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
ax.barh([r["method"] for r in rows], x, height=0.55, xerr=err, error_kw={"ecolor": "#52514e", "elinewidth": 1.2},
        color=["#2a78d6" if "default" in r["method"] else "#b9c4d0" for r in rows])
for i, r in enumerate(rows):
    ax.text(r["ndcg_ci"][1] + 0.01, i, f"{r['ndcg@10']:.3f}", va="center", color="#0b0b0b", fontsize=9)
ax.set_xlim(0, 0.65)
ax.set_xlabel("NDCG@10, 400 queries, 95% interval")
ax.set_title("BM25 in SQL is the main gain; weak vectors only hurt", loc="left", fontsize=11)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(out / "retrieval.png")
