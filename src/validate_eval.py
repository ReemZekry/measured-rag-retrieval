"""Fail loudly if the evaluation set and the corpus drift apart.

Every question names the passage that answers it and the facts that passage must
contain. If a chunk id changes or a fact moves, this exits non-zero instead of
letting the score quietly change meaning.
"""
import json, sys
from pathlib import Path

import evalset

def main():
    chunks = {c["chunk_id"]: c for c in evalset.load_chunks()}
    problems, n = [], 0
    for q in evalset.load():          # raises if an anchor no longer resolves
        n += 1
        for cid in q["gold"]:
            if cid not in chunks:
                problems.append(f'{q["qid"]}: gold chunk {cid} missing from the corpus')
                continue
            low = chunks[cid]["text"].lower()
            for fact in q["check"]:
                if fact.lower() not in low:
                    problems.append(f'{q["qid"]}: gold passage does not contain "{fact}"')
        if not q["question"].strip():
            problems.append(f'{q["qid"]}: empty question')
    if problems:
        print(f"{len(problems)} problem(s) in {n} questions:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print(f"ok: {n} questions, every gold passage present and carrying its facts")

if __name__ == "__main__":
    main()
