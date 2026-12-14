"""Anonymise experiment files for blind grading (Stage 9+).

    python scripts/prepare_grading.py <src.jsonl> <dst.jsonl> [seed]                       # Stage 9 shape (one file, field "variant")
    python scripts/prepare_grading.py <dst.jsonl> --seed=N --class=complex <src1.jsonl> <src2.jsonl> ...   # Stage 10 shape (one file per version)

Writes one line per (request, system): the request text and its labels, the answer, the names of the
tools called (for provenance), Stage 10's tool results (first 500 characters each) and retrieved ids,
and an anonymous system letter. The system -> letter mapping is shuffled with the seed (0 = order of
appearance), printed, and must be recorded with the grades, never shown to the graders. Node paths,
predicted levels, model-call counts, tokens, cost and latency are left out so the graders see only
what a student would see plus the tool evidence.
"""
import json
import random
import sys
from pathlib import Path

LABELS = ("id", "label", "complexity", "intent", "hops", "parts", "expected", "success_rule", "in_corpus", "notes")
WITHHELD = {"complexity_predicted", "intent_predicted", "nodes", "model_calls", "tokens", "embedding_tokens", "cost_usd", "latency_s", "budget_stop", "run_at"}

args = sys.argv[1:]
opts = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if a.startswith("--")}
paths = [Path(a) for a in args if not a.startswith("--")]
if len(paths) >= 2 and paths[1].suffix == ".jsonl" and not opts and len(paths) <= 3 and paths[0].exists() and (len(paths) == 2 or paths[2].stem.isdigit()):
    srcs, dst, seed = [paths[0]], paths[1], int(paths[2].name) if len(paths) == 3 else 0        # Stage 9 shape
else:
    dst, srcs, seed = paths[0], paths[1:], int(opts.get("--seed", 0))
only = opts.get("--class")
rows = []
for src in srcs:
    for l in src.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            r["_system"] = r.get("version") or r.get("variant")
            if only is None or r.get("complexity") == only:
                rows.append(r)
systems = list(dict.fromkeys(r["_system"] for r in rows))
if seed:
    random.Random(seed).shuffle(systems)
letters = {v: chr(ord("A") + i) for i, v in enumerate(systems)}
numbers = {k: i + 1 for i, k in enumerate(dict.fromkeys(r.get("id") or r["text"] for r in rows))}
out = []
for r in rows:
    o = {"q": numbers[r.get("id") or r["text"]], "system": letters[r["_system"]], "text": r["text"],
         **{k: r[k] for k in LABELS if k in r}, "answer": r.get("answer"),
         "tools_called": [c["name"] for c in r.get("tool_calls", [])]}
    if "tool_results" in r:
        o["tool_results"] = r["tool_results"]
    if "retrieved" in r:
        o["retrieved"] = r["retrieved"]
    o["error"] = r.get("error")
    assert not (set(o) & WITHHELD)
    out.append(o)
dst.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
print(f"wrote {dst}: {len(out)} rows; seed {seed}; mapping (keep out of the graders' sight): {letters}")
