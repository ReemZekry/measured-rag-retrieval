"""Answer each evaluation question from the retrieved passages with a local model.

Resumable: one JSON line per (config, question) appended to results/generation.jsonl,
so a slow machine can finish the run over several invocations.
"""
import argparse, json, os, time
from pathlib import Path

import retrieval as R

MODEL_PATH = os.environ.get("LOCAL_LLM", "/workspace/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
OUT = Path("results/generation.jsonl")
TOP_K = 5
PASSAGE_CHARS = 400

SYSTEM = ("You answer questions about job postings using only the numbered passages you are given. "
          "Answer in one sentence, and name the role and company the passage comes from. "
          "If the passages do not answer the question, reply exactly: Not in the provided passages.")

def build_prompt(question, passages):
    ctx = "\n\n".join(f"[{i+1}] {p['title']} at {p['company']}: {p['text'][:PASSAGE_CHARS]}"
                      for i, p in enumerate(passages))
    return f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="dense,hybrid_rrf_rerank")
    ap.add_argument("--max-seconds", type=float, default=100)
    ap.add_argument("--qids", default="", help="comma-separated qids to generate (default: all)")
    args = ap.parse_args()
    runs = json.load(open("results/retrieval_runs.json"))
    r = R.Retriever()
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        for line in open(OUT):
            d = json.loads(line)
            done.add((d["config"], d["qid"]))
    from llama_cpp import Llama
    llm = Llama(model_path=MODEL_PATH, n_ctx=3072, n_threads=2, verbose=False)
    t0 = time.time()
    for cfg in args.configs.split(","):
        for q in runs[cfg]["per_question"]:
            if args.qids and q["qid"] not in args.qids.split(","):
                continue
            if (cfg, q["qid"]) in done:
                continue
            if time.time() - t0 > args.max_seconds:
                print(f"partial: {len(done)} done, rerun to continue")
                return
            passages = [r.meta(cid) for cid in q["retrieved"][:TOP_K]]
            prompt = build_prompt(q["question"], passages)
            t1 = time.perf_counter()
            out = llm.create_chat_completion(
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                max_tokens=120, temperature=0.0)
            dt = time.perf_counter() - t1
            rec = {"config": cfg, "qid": q["qid"], "question": q["question"], "gold": q["gold"],
                   "retrieved": q["retrieved"][:TOP_K],
                   # The generator sees each passage with its provenance, so a claim that names
                   # the hiring company is grounded in the context the judge is given too.
                   "contexts": [f'{r.meta(cid)["title"]} at {r.meta(cid)["company"]}: {r.text(cid)[:900]}'
                                for cid in q["retrieved"][:TOP_K]],
                   "answer": out["choices"][0]["message"]["content"].strip(),
                   "tokens_in": out["usage"]["prompt_tokens"], "tokens_out": out["usage"]["completion_tokens"],
                   "gen_seconds": dt}
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done.add((cfg, q["qid"]))
    print(f"complete: {len(done)} generations in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
