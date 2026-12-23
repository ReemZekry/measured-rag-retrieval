"""Load the evaluation set and resolve each question's gold passage.

Gold is stored as a document id plus a quoted anchor rather than a chunk id, so the
set survives re-chunking and a refreshed corpus. Resolution picks the chunk of that
document which contains the anchor, breaking ties by the recorded position.
"""
import json
from collections import defaultdict
from pathlib import Path

Q = Path("data/eval/questions.jsonl")
CHUNKS = Path("data/index/chunks.jsonl")

def load_chunks(path=CHUNKS):
    return [json.loads(l) for l in open(path)]

def chunks_by_doc(chunks):
    d = defaultdict(list)
    for c in chunks:
        d[c["doc_id"]].append(c)
    return d

def resolve(question, by_doc):
    cands = [(i, c) for i, c in enumerate(by_doc.get(question["doc_id"], []))
             if question["anchor"].lower() in c["text"].lower()]
    if not cands:
        return None
    i, c = min(cands, key=lambda ic: abs(ic[0] - question.get("chunk_pos", 0)))
    return c["chunk_id"]

def load(with_gold=True, chunks=None):
    chunks = chunks or load_chunks()
    by_doc = chunks_by_doc(chunks)
    out, unresolved = [], []
    for line in open(Q):
        q = json.loads(line)
        if with_gold:
            cid = resolve(q, by_doc)
            if cid is None:
                unresolved.append(q["qid"])
                continue
            q["gold"] = [cid]
        out.append(q)
    if unresolved:
        raise SystemExit(f"could not resolve gold passage for: {', '.join(unresolved)}")
    return out
