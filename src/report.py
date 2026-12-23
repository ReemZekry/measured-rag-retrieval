"""Turn the result files into the results table, the chart and results/results.md."""
import json, statistics
from pathlib import Path

RES = Path("results")
ORDER = ["dense", "hybrid_rrf", "hybrid_rrf_rerank"]
LABEL = {"dense": "Dense only (baseline)", "hybrid_rrf": "Hybrid: dense + BM25, RRF",
         "hybrid_rrf_rerank": "Hybrid + cross-encoder re-rank"}
# Published list prices used to turn measured token counts into a cost per query.
# Source and date are recorded in results/cost_basis.json by record_prices.py.
PRICES = {"in_per_mtok": 0.15, "out_per_mtok": 0.60}

def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []

def main():
    runs = json.load(open(RES / "retrieval_runs.json"))
    gens = load_jsonl(RES / "generation.jsonl")
    ragas = load_jsonl(RES / "ragas_scores.jsonl")
    rows = []
    for cfg in ORDER:
        s = runs[cfg]["summary"]
        g = [x for x in gens if x["config"] == cfg]
        r = [x for x in ragas if x["config"] == cfg and x["value"] is not None]
        def m(metric):
            v = [x["value"] for x in r if x["metric"] == metric]
            return statistics.mean(v) if v else None
        cost = None
        if g:
            tok_in = statistics.mean(x["tokens_in"] for x in g)
            tok_out = statistics.mean(x["tokens_out"] for x in g)
            cost = tok_in / 1e6 * PRICES["in_per_mtok"] + tok_out / 1e6 * PRICES["out_per_mtok"]
        rows.append({
            "config": cfg, "label": LABEL[cfg],
            "recall@1": s["recall@1"], "recall@5": s["recall@5"], "recall@10": s["recall@10"],
            "ndcg@10": s["ndcg@10"], "mrr@10": s["mrr@10"],
            "p50_ms": s["p50_ms"], "p95_ms": s["p95_ms"],
            "faithfulness": m("faithfulness"), "answer_relevancy": m("answer_relevancy"),
            "context_precision": m("context_precision"),
            "ragas_n": len({x["qid"] for x in r}),
            "gen_latency_s": statistics.mean(x["gen_seconds"] for x in g) if g else None,
            "cost_per_query_usd": cost,
        })
    RES.mkdir(exist_ok=True)
    json.dump(rows, open(RES / "summary.json", "w"), indent=1)

    def f(v, p=3):
        return "n/a" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
    header = ("| Pipeline | Recall@1 | Recall@5 | Recall@10 | nDCG@10 | MRR@10 | p50 (ms) | p95 (ms) | "
              "Faithfulness | Answer relevancy | Context precision | Cost / query (USD) |")
    sep = "|" + "---|" * 12
    lines = [header, sep]
    for r in rows:
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["label"], f(r["recall@1"]), f(r["recall@5"]), f(r["recall@10"]), f(r["ndcg@10"]),
            f(r["mrr@10"]), f(r["p50_ms"], 1), f(r["p95_ms"], 1), f(r["faithfulness"]),
            f(r["answer_relevancy"]), f(r["context_precision"]),
            "n/a" if r["cost_per_query_usd"] is None else f"${r['cost_per_query_usd']:.6f}"))
    table = "\n".join(lines)
    md = ["# Results", "",
          f"Retrieval metrics: all {runs[ORDER[0]]['summary']['n']} questions. "
          f"RAGAS metrics: {rows[-1]['ragas_n']} questions (paired across pipelines).", "",
          table, "",
          "Latency is end-to-end retrieval time per question on 2 vCPU, no GPU: query embedding, "
          "index search, fusion and, where present, re-ranking. Generation latency and cost are "
          "excluded from p50/p95 and reported separately.", ""]
    (RES / "results.md").write_text("\n".join(md))
    readme = Path("README.md")
    if readme.exists():
        text = readme.read_text()
        a = text.find("<!--RESULTS_TABLE_START-->")
        b = text.find("<!--RESULTS_TABLE_END-->")
        if a != -1 and b != -1:
            readme.write_text(text[:a] + "<!--RESULTS_TABLE_START-->\n" + table +
                              "\n" + text[b:])
    print(table)
    print("\nwrote results/results.md and results/summary.json")

if __name__ == "__main__":
    main()
