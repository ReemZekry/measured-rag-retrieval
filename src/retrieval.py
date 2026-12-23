"""Retrieval strategies under test: dense, BM25, reciprocal-rank fusion, cross-encoder re-ranking."""
import json, os, re, time
from pathlib import Path

import numpy as np

IDX = Path("data/index")
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
STOP = set("a an the and or of to in for with on at by is are be as that this it you your we our "
           "their they will can who what which your us from".split())

def tokenize(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]

class Retriever:
    """Lazily loads each index so a run only pays for what it uses."""

    def __init__(self, index_dir=IDX):
        self.dir = Path(index_dir)
        self.chunks = [json.loads(l) for l in open(self.dir / "chunks.jsonl")]
        self.ids = [c["chunk_id"] for c in self.chunks]
        self._faiss = self._embedder = self._bm25 = self._ce = None

    # -- components -------------------------------------------------------
    @property
    def faiss(self):
        if self._faiss is None:
            import faiss
            self._faiss = faiss.read_index(str(self.dir / "dense.faiss"))
        return self._faiss

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(EMB_MODEL, device="cpu")
        return self._embedder

    @property
    def bm25(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        return self._bm25

    @property
    def cross_encoder(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder
            self._ce = CrossEncoder(CE_MODEL, device="cpu")
        return self._ce

    # -- stages -----------------------------------------------------------
    def dense(self, query, k=10):
        t0 = time.perf_counter()
        qv = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        t1 = time.perf_counter()
        scores, idx = self.faiss.search(qv.astype("float32"), k)
        t2 = time.perf_counter()
        hits = [(self.ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        return hits, {"embed_ms": (t1 - t0) * 1000, "search_ms": (t2 - t1) * 1000}

    def bm25_search(self, query, k=50):
        t0 = time.perf_counter()
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        t1 = time.perf_counter()
        return [(self.ids[i], float(scores[i])) for i in order], {"search_ms": (t1 - t0) * 1000}

    @staticmethod
    def rrf(ranked_lists, k=60, top_n=10):
        """Reciprocal rank fusion: score(d) = sum 1/(k + rank_i(d))."""
        fused = {}
        for lst in ranked_lists:
            for rank, (cid, _score) in enumerate(lst, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:top_n]

    def rerank(self, query, candidates, top_n=10):
        t0 = time.perf_counter()
        pairs = [(query, self.chunks[self.ids.index(cid)]["text"]) for cid, _ in candidates]
        scores = self.cross_encoder.predict(pairs, show_progress_bar=False)
        order = np.argsort(scores)[::-1][:top_n]
        t1 = time.perf_counter()
        return [(candidates[i][0], float(scores[i])) for i in order], {"rerank_ms": (t1 - t0) * 1000}

    def text(self, cid):
        return self.chunks[self.ids.index(cid)]["text"]

    def meta(self, cid):
        return self.chunks[self.ids.index(cid)]

# -- pipelines ------------------------------------------------------------
def run_dense(r, q, top_k=10):
    hits, t = r.dense(q, k=top_k)
    t["total_ms"] = sum(t.values())
    return hits, t

def run_hybrid(r, q, top_k=10, depth=50, rrf_k=60):
    t0 = time.perf_counter()
    dense_hits, td = r.dense(q, k=depth)
    bm25_hits, tb = r.bm25_search(q, k=depth)
    fused = r.rrf([dense_hits, bm25_hits], k=rrf_k, top_n=top_k)
    t1 = time.perf_counter()
    return fused, {"embed_ms": td["embed_ms"], "dense_search_ms": td["search_ms"],
                   "bm25_ms": tb["search_ms"], "fuse_ms": (t1 - t0) * 1000 - td["embed_ms"] - td["search_ms"] - tb["search_ms"],
                   "total_ms": (t1 - t0) * 1000}

def run_hybrid_rerank(r, q, top_k=10, depth=50, rrf_k=60, rerank_depth=20):
    t0 = time.perf_counter()
    dense_hits, td = r.dense(q, k=depth)
    bm25_hits, tb = r.bm25_search(q, k=depth)
    fused = r.rrf([dense_hits, bm25_hits], k=rrf_k, top_n=rerank_depth)
    t1 = time.perf_counter()
    reranked, tr = r.rerank(q, fused, top_n=top_k)
    t2 = time.perf_counter()
    return reranked, {"embed_ms": td["embed_ms"], "dense_search_ms": td["search_ms"],
                      "bm25_ms": tb["search_ms"], "fuse_ms": (t1 - t0) * 1000 - td["embed_ms"] - td["search_ms"] - tb["search_ms"],
                      "rerank_ms": tr["rerank_ms"], "total_ms": (t2 - t0) * 1000}

PIPELINES = {"dense": run_dense, "hybrid_rrf": run_hybrid, "hybrid_rrf_rerank": run_hybrid_rerank}
