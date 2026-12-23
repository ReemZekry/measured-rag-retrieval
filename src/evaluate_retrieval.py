"""Run every pipeline over the evaluation set and report retrieval metrics and latency."""
import argparse, json, math, statistics, time
from pathlib import Path
import evalset
import retrieval as R

RESULTS = Path("results")

def dcg(rels):
    return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(rels))

def metrics_for(ranked_ids, gold, ks=(1, 5, 10)):
    out = {}
    for k in ks:
        out[f"recall@{k}"] = 1.0 if set(gold) & set(ranked_ids[:k]) else 0.0
    rels = [1 if cid in gold else 0 for cid in ranked_ids[:10]]
    ideal = sorted(rels, reverse=True)
    out["ndcg@10"] = dcg(rels) / dcg(ideal) if any(ideal) else 0.0
    mrr = 0.0
    for i, cid in enumerate(ranked_ids[:10], start=1):
        if cid in gold:
            mrr = 1.0 / i
            break
    out["mrr@10"] = mrr
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipelines", default="dense,hybrid_rrf,hybrid_rrf_rerank")
    ap.add_argument("--out", default="results/retrieval_runs.json")
    args = ap.parse_args()
    questions = evalset.load()
    r = R.Retriever()
    all_runs = {}
    for name in args.pipelines.split(","):
        fn = R.PIPELINES[name]
        per_q, lat = [], []
        fn(r, "warm up the model and index")   # excluded from timings
        t_start = time.perf_counter()
        for q in questions:
            hits, timing = fn(r, q["question"])
            ids = [cid for cid, _ in hits]
            m = metrics_for(ids, q["gold"])
            per_q.append({"qid": q["qid"], "question": q["question"], "gold": q["gold"],
                          "retrieved": ids, "scores": [s for _, s in hits],
                          "metrics": m, "timing": timing})
            lat.append(timing["total_ms"])
        lat_sorted = sorted(lat)
        agg = {k: statistics.mean(x["metrics"][k] for x in per_q) for k in per_q[0]["metrics"]}
        agg["p50_ms"] = statistics.median(lat_sorted)
        agg["p95_ms"] = lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))]
        agg["mean_ms"] = statistics.mean(lat)
        agg["n"] = len(per_q)
        agg["wall_s"] = time.perf_counter() - t_start
        all_runs[name] = {"summary": agg, "per_question": per_q}
        print(f"{name:20s} " + " ".join(f"{k}={v:.3f}" for k, v in agg.items() if isinstance(v, float)))
    RESULTS.mkdir(exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_runs, f, indent=1)
    print("wrote", args.out)

if __name__ == "__main__":
    main()
