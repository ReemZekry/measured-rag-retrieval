"""Quality against latency for the three pipelines."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = json.load(open("results/summary.json"))
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for r in rows:
    ax.scatter(r["p95_ms"], r["recall@10"], s=90)
    ax.annotate(r["label"].replace(" (baseline)", "").replace("Hybrid: ", ""),
                (r["p95_ms"], r["recall@10"]), textcoords="offset points", xytext=(8, 6), fontsize=9)
ax.set_xscale("log")
ax.set_xlabel("p95 retrieval latency per query (ms, log scale)")
ax.set_ylabel("Recall@10")
ax.set_title("Retrieval quality against latency, 60-question evaluation set")
ax.grid(alpha=0.3, which="both")
ax.set_ylim(min(r["recall@10"] for r in rows) - 0.08, 1.03)
ax.margins(x=0.22)
Path("results").mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig("results/quality_vs_latency.svg")
print("wrote results/quality_vs_latency.svg")
