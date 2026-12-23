"""Score the generated answers with RAGAS: faithfulness, answer relevancy, context precision.

The judge is a local instruction-tuned model constrained to JSON, so the scores are
reproducible without an API key. Every score is written as it is produced, so a run
can be resumed on a slow machine.
"""
import argparse, asyncio, json, os, re, time
from pathlib import Path

import numpy as np

MODEL_PATH = os.environ.get("LOCAL_LLM", "/workspace/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
GEN = Path("results/generation.jsonl")
OUT = Path("results/ragas_scores.jsonl")

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecisionWithoutReference

class LocalJudge(InstructorBaseRagasLLM):
    """RAGAS judge backed by llama.cpp with a JSON schema constraint."""

    def __init__(self, llm, max_tokens=int(os.environ.get("JUDGE_MAX_TOKENS", "450"))):
        self.llm = llm
        self.max_tokens = max_tokens
        self.calls = 0

    def generate(self, prompt, response_model):
        return asyncio.run(self.agenerate(prompt, response_model))

    async def agenerate(self, prompt, response_model):
        schema = json.dumps(response_model.model_json_schema())
        use_schema = os.environ.get("JUDGE_SCHEMA", "1") == "1"
        last = None
        for _ in range(int(os.environ.get("JUDGE_RETRIES", "3"))):
            kwargs = {"max_tokens": self.max_tokens, "temperature": 0.0}
            if use_schema:
                kwargs["response_format"] = {"type": "json_object", "schema": schema}
            out = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}], **kwargs)
            self.calls += 1
            text = out["choices"][0]["message"]["content"]
            try:
                return response_model.model_validate_json(text)
            except Exception as e:
                m = re.search(r"\{.*\}", text, re.S)   # tolerate prose around the JSON
                if m:
                    try:
                        return response_model.model_validate_json(m.group(0))
                    except Exception as e2:
                        last = e2
                        continue
                last = e
        raise last

class STEmbeddings(BaseRagasEmbedding):
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_text(self, text, **kwargs):
        return self.embed_texts([text], **kwargs)[0]

    def embed_texts(self, texts, **kwargs):
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text, **kwargs)

    async def aembed_texts(self, texts, **kwargs):
        return self.embed_texts(texts, **kwargs)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="dense,hybrid_rrf_rerank")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=100)
    ap.add_argument("--max-q", type=int, default=0, help="only the first N questions per config")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(GEN)]
    rows = [r for r in rows if r["config"] in args.configs.split(",")]
    if args.max_q:
        keep = sorted({r["qid"] for r in rows})[: args.max_q]
        rows = [r for r in rows if r["qid"] in keep]
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if OUT.exists():
        for line in open(OUT):
            d = json.loads(line)
            done.add((d["config"], d["qid"], d["metric"]))
    from llama_cpp import Llama
    llm = Llama(model_path=MODEL_PATH, n_ctx=4096, n_threads=2, verbose=False)
    judge = LocalJudge(llm)
    emb = STEmbeddings()
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=emb, strictness=1),
        "context_precision": ContextPrecisionWithoutReference(llm=judge),
    }
    t0 = time.time()
    for r in rows:
        for name, metric in metrics.items():
            if (r["config"], r["qid"], name) in done:
                continue
            if time.time() - t0 > args.max_seconds:
                print(f"partial: {len(done)} scores, rerun to continue")
                return
            try:
                kwargs = {"user_input": r["question"], "response": r["answer"]}
                if name != "answer_relevancy":
                    kwargs["retrieved_contexts"] = r["contexts"]
                res = asyncio.run(metric.ascore(**kwargs))
                value, err = float(res.value), None
            except Exception as e:
                value, err = None, f"{type(e).__name__}: {str(e)[:200]}"
            with open(OUT, "a") as f:
                f.write(json.dumps({"config": r["config"], "qid": r["qid"], "metric": name,
                                    "value": value, "error": err}) + "\n")
            done.add((r["config"], r["qid"], name))
    print(f"complete: {len(done)} scores in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
