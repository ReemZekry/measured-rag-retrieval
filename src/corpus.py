"""Corpus loading and chunking.

The unit of retrieval is a passage: a fixed-size window of a job posting with
overlap, because a posting is far longer than the 256-token window the
bi-encoder was trained on. Gold labels in the evaluation set are passage ids.
"""
import json, re
from pathlib import Path

CORPUS = Path("data/corpus/postings.jsonl")
CHUNK_WORDS = 110
OVERLAP_WORDS = 25
MIN_WORDS = 25
MAX_DOC_CHARS = 9000   # trim boilerplate tails; the median posting is ~7k

def load_postings(path=CORPUS):
    out = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            d["text"] = d["text"][:MAX_DOC_CHARS]
            out.append(d)
    return out

def _clean(t):
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()

def chunk_docs(docs):
    chunks = []
    for d in docs:
        words = _clean(d["text"]).split()
        if len(words) < MIN_WORDS:
            continue
        step = CHUNK_WORDS - OVERLAP_WORDS
        i = 0
        while i < len(words):
            piece = words[i:i + CHUNK_WORDS]
            if len(piece) < MIN_WORDS and i > 0:
                break
            chunks.append({
                "chunk_id": f"{d['id']}#c{len(chunks):05d}",
                "doc_id": d["id"], "company": d["company"], "title": d["title"],
                "location": d.get("location", ""), "url": d.get("url", ""),
                "text": " ".join(piece),
            })
            i += step
    return chunks

def build(out="data/index/chunks.jsonl"):
    docs = load_postings()
    chunks = chunk_docs(docs)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"docs={len(docs)} chunks={len(chunks)} "
          f"avg_words={sum(len(c['text'].split()) for c in chunks)/max(1,len(chunks)):.0f}")
    return chunks

if __name__ == "__main__":
    build()
