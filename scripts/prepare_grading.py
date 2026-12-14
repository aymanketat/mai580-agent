"""Anonymise an experiment file for blind grading (Stage 9+).

    python scripts/prepare_grading.py eval/results/stage09_short.jsonl eval/results/stage09_short_grading_input.jsonl [seed]

Writes one line per (request, system): the request text and its labels, the answer, the names of
the tools called (for provenance), and an anonymous system letter. The variant -> letter mapping is shuffled with the seed (default 0 = in
order of appearance), printed, and must be recorded with the grades, never shown to the graders. Plans, steps, node
paths, tokens and latency are left out so the graders see only what a student would see.
"""
import json
import random
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
variants = list(dict.fromkeys(r["variant"] for r in rows))
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if seed:
    random.Random(seed).shuffle(variants)
letters = {v: chr(ord("A") + i) for i, v in enumerate(variants)}
numbers = {k: i + 1 for i, k in enumerate(dict.fromkeys(r.get("id") or r["text"] for r in rows))}
out = []
for i, r in enumerate(rows):
    out.append({"q": numbers[r.get("id") or r["text"]], "system": letters[r["variant"]], "text": r["text"],
                **{k: r[k] for k in ("id", "label", "parts", "expected", "notes") if k in r},
                "answer": r.get("answer"), "tools_called": [c["name"] for c in r.get("tool_calls", [])], "error": r.get("error")})
dst.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
print(f"wrote {dst}: {len(out)} rows; seed {seed}; mapping (keep out of the graders' sight): {letters}")
