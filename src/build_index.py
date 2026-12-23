"""Embed passages and build the dense index (faiss, exact inner product).

Resumable: embeddings are written in shards so a slow machine can build the
index over several runs. `python src/build_index.py` loops until complete.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np

CHUNKS = Path("data/index/chunks.jsonl")
OUT = Path("data/index")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 64
SHARD = 2000

def load_chunks():
    return [json.loads(l) for l in open(CHUNKS)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, default=1e9)
    args = ap.parse_args()
    chunks = load_chunks()
    n = len(chunks)
    os.environ.setdefault("HF_HOME", "/workspace/.hf")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    model = SentenceTransformer(MODEL, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    texts = [c["text"] for c in chunks]
    done = 0
    while done < n:
        shard_path = OUT / f"emb_{done:06d}.npy"
        end = min(done + SHARD, n)
        if shard_path.exists():
            done = end
            continue
        if time.time() - t0 > args.max_seconds:
            print(f"partial: {done}/{n} embedded, rerun to continue")
            return
        vecs = model.encode(texts[done:end], batch_size=BATCH, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
        np.save(shard_path, vecs.astype("float32"))
        done = end
        print(f"embedded {done}/{n} in {time.time()-t0:.0f}s", flush=True)
    # merge shards
    parts = sorted(OUT.glob("emb_*.npy"))
    mat = np.vstack([np.load(p) for p in parts]).astype("float32")
    np.save(OUT / "embeddings.npy", mat)
    import faiss
    index = faiss.IndexFlatIP(dim)
    index.add(mat)
    faiss.write_index(index, str(OUT / "dense.faiss"))
    print(f"index built: {mat.shape} dim={dim}")

if __name__ == "__main__":
    main()
