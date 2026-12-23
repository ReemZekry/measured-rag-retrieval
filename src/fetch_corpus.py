"""Fetch a snapshot of public AI/DS job postings from company ATS job boards.

Greenhouse and Ashby both expose public, unauthenticated job-board JSON APIs.
We snapshot the postings to data/corpus/postings.jsonl so the evaluation set
stays reproducible even after the live postings change or expire.
"""
import json, re, sys, time, urllib.request, hashlib
from pathlib import Path

OUT = Path("data/corpus/postings.jsonl")
GREENHOUSE = ["anthropic","scaleai","databricks","figma","datadog","gitlab","mongodb",
              "reddit","robinhood","affirm","instacart","coinbase","dropbox","asana","stripe"]
ASHBY = ["openai","elevenlabs","cohere","langchain","modal","notion","sierra","harvey","writer","ramp","replit","linear"]
# Titles that put a posting in the CV-matching domain this service serves.
TITLE_RE = re.compile(r"\b(AI|A\.I\.|ML|machine learning|data scien|research engineer|applied AI|"
                      r"generative|genai|LLM|forward deployed|deep learning|NLP|retrieval|"
                      r"AI engineer|data engineer|analytics engineer)\b", re.I)

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research corpus snapshot)"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)

def strip_html(h):
    h = h or ""
    # unescape first, then strip tags, twice: ATS boards double-escape their HTML,
    # so a single pass leaves literal <p> tags in the extracted text.
    for _ in range(2):
        h = (h.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<")
              .replace("&gt;", ">").replace("&#39;", "'").replace("&quot;", '"')
              .replace("&rsquo;", "'").replace("&ldquo;", '"').replace("&rdquo;", '"'))
        h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h)
        h = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</h[1-6]>|</div>", "\n", h)
        h = re.sub(r"(?s)<[^>]+>", " ", h)
    h = re.sub(r"[ \t\xa0]+", " ", h)
    h = re.sub(r"\n\s*\n+", "\n", h)
    return h.strip()

def main():
    docs, seen = [], set()
    for slug in GREENHOUSE:
        try:
            data = get(f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true")
        except Exception as e:
            print(f"greenhouse/{slug}: fetch failed ({type(e).__name__})", file=sys.stderr); continue
        n = 0
        for j in data.get("jobs", []):
            title = j.get("title", "")
            if not TITLE_RE.search(title): continue
            text = strip_html(j.get("content", ""))
            if len(text) < 600: continue
            loc = (j.get("location") or {}).get("name", "")
            key = (slug, title, loc)
            if key in seen: continue
            seen.add(key)
            docs.append({"id": f"gh-{slug}-{j['id']}", "source": "greenhouse", "board": slug,
                         "company": slug, "title": title, "location": loc,
                         "url": j.get("absolute_url", ""), "updated": j.get("updated_at", ""),
                         "text": text})
            n += 1
        print(f"greenhouse/{slug}: kept {n}", file=sys.stderr)
    for slug in ASHBY:
        try:
            data = get(f"https://api.ashbyhq.com/posting-api/job-board/{slug}")
        except Exception as e:
            print(f"ashby/{slug}: fetch failed ({type(e).__name__})", file=sys.stderr); continue
        n = 0
        for j in data.get("jobs", []):
            title = j.get("title", "")
            if not TITLE_RE.search(title): continue
            desc = j.get("descriptionPlain") or strip_html(j.get("descriptionHtml", ""))
            if len(desc) < 600: continue
            loc = j.get("location", "")
            key = (slug, title, loc)
            if key in seen: continue
            seen.add(key)
            docs.append({"id": f"ash-{slug}-{j['id'][:8]}", "source": "ashby", "board": slug,
                         "company": slug, "title": title, "location": loc,
                         "url": j.get("jobUrl", ""), "updated": j.get("publishedAt", ""),
                         "text": desc})
            n += 1
        print(f"ashby/{slug}: kept {n}", file=sys.stderr)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for d in docs: f.write(json.dumps(d) + "\n")
    print(f"wrote {len(docs)} postings to {OUT}")
    print(f"total chars: {sum(len(d['text']) for d in docs):,}")

if __name__ == "__main__":
    main()
