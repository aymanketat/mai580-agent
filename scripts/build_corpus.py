"""Write the RAG corpus: one Markdown document per catalogue paper in data/papers/.

    python scripts/build_corpus.py

The text is the real arXiv record (title, authors, year, categories, abstract) from
data/papers.json, so every retrieval question has a verifiable correct source: the arXiv id in the
file name. Re-run after scripts/build_catalogue.py.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "papers"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    CORPUS.mkdir(parents=True, exist_ok=True)
    for arxiv_id, p in sorted(papers.items()):
        text = (f"# {p['title']}\n\n"
                f"arXiv: {arxiv_id} · {p['published']} · {', '.join(p['categories'])}\n\n"
                f"Authors: {', '.join(p['authors'])}\n\n"
                f"## Abstract\n\n{p['abstract']}\n")
        (CORPUS / f"{arxiv_id}.md").write_text(text, encoding="utf-8", newline="\n")   # same bytes on every OS
    print(f"wrote {len(papers)} documents to {CORPUS}")
