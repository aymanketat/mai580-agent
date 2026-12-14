"""Aggregate a blind grading panel's verdicts from a Claude Code workflow journal (Stage 9+).

    python scripts/aggregate_grades.py <journal.jsonl> <out.json> <input.jsonl> "<panel description>" [--parts]

Majority vote (>= 2 of 3) for success and content_only_success, median score; --parts for the
part-by-part schema of the long set. The variant letters come from the mapping printed by
scripts/prepare_grading.py and are recorded in the output, never shown to the graders.
"""
import json
import statistics
import sys
from pathlib import Path

journal, out_path, input_path, panel = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]   # then [--parts] [--mapping=A=…,B=…] [--prompt=…] [--date=…]
parts_mode = "--parts" in sys.argv
mapping = {"A": "loop", "B": "planner"}                 # Stage 9 default; override with --mapping=A=planner,B=loop (any number of systems)
prompt_doc, date = "eval/grading/stage09_grading_prompt.md", "2026-12-14"
for arg in sys.argv[5:]:                                # (the mapping prepare_grading.py printed for a seeded shuffle)
    if arg.startswith("--mapping="):
        mapping = dict(pair.split("=") for pair in arg.removeprefix("--mapping=").split(","))
    elif arg.startswith("--prompt="):
        prompt_doc = arg.removeprefix("--prompt=")
    elif arg.startswith("--date="):
        date = arg.removeprefix("--date=")
labels, graders = {}, {}
for line in journal.read_text(encoding="utf-8").splitlines():
    e = json.loads(line)
    if e.get("type") == "started":
        labels[e["key"]] = e["label"]
    if e.get("type") == "result" and labels.get(e["key"], "").startswith("grader:"):
        graders[labels[e["key"]]] = e["result"]
assert len(graders) == 3, graders.keys()
key = "id" if parts_mode else "q"
per = {}
for g, res in sorted(graders.items()):
    for row in res["grades"]:
        per.setdefault((row[key], row["system"]), []).append({"grader": g, **row})
agg = []
for (k, sysm), gs in sorted(per.items(), key=lambda kv: (str(kv[0][0]).zfill(3), kv[0][1])):
    row = {key: k, "system": sysm, "variant": mapping[sysm],
           "success_votes": sum(x["success"] for x in gs), "success": sum(x["success"] for x in gs) >= 2,
           "content_votes": sum(x["content_only_success"] for x in gs),
           "content_only_success": sum(x["content_only_success"] for x in gs) >= 2,
           "scores": [x["score"] for x in gs], "median_score": statistics.median(x["score"] for x in gs),
           "factual_errors": sorted({e for x in gs for e in x["factual_errors"]}),
           "unsupported_claims": sorted({e for x in gs for e in x["unsupported_claims"]}),
           "provenance_gaps": sorted({e for x in gs for e in x["provenance_gaps"]}),
           "comments": [x["comment"] for x in gs], "uncertainty": [x["uncertainty_note"] for x in gs]}
    if parts_mode:
        row["parts_correct"] = [x["parts_correct"] for x in gs]
        row["median_parts_correct"] = statistics.median(x["parts_correct"] for x in gs)
        row["parts_delivered"] = [x["parts_delivered"] for x in gs]
        # per part: majority on delivered/traceable, modal correctness
        parts = {}
        for x in gs:
            for p in x["parts"]:
                parts.setdefault(p["part"], []).append(p)
        row["parts"] = {name: {"delivered": sum(p["delivered"] for p in ps) >= 2,
                               "correct": statistics.mode([p["correct"] for p in ps]),
                               "traceable": sum(p["traceable"] for p in ps) >= 2}
                        for name, ps in sorted(parts.items())}
    else:
        if any("relevance" in x for x in gs):
            row["relevance"] = [x.get("relevance") for x in gs]
    for field in ("outcome", "expected_fact_correct", "grounded", "cites_source", "relevance_ok"):   # Stage 10 class fields
        if any(field in x for x in gs):
            values = [x.get(field) for x in gs]
            row[field + "_votes"] = values
            row[field] = statistics.mode(values) if all(v is not None for v in values) else None
    agg.append(row)
out = {"meta": {"date": date, "panel": panel,
                "graders": "3 independent Claude Code agents, model claude-fable-5-1; lenses: strict provenance / graduate student / methodologist",
                "prompt": prompt_doc, "input": input_path, "mapping": mapping,
                "aggregation": "success and content_only_success by majority (>=2 of 3); score = median",
                "overall": {g: r["overall"] for g, r in sorted(graders.items())}},
       "grades": agg, "raw": {g: r["grades"] for g, r in sorted(graders.items())}}
out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out_path}")
for sysm in sorted(mapping):
    rows = [a for a in agg if a["system"] == sysm]
    if not rows:
        continue
    extra = f" parts correct {sum(a['median_parts_correct'] for a in rows):.0f}/{5*len(rows)}" if parts_mode else ""
    print(f"{mapping[sysm]:8s} success {sum(a['success'] for a in rows)}/{len(rows)} content-only "
          f"{sum(a['content_only_success'] for a in rows)}/{len(rows)} mean median score "
          f"{statistics.mean(a['median_score'] for a in rows):.2f}{extra}")
    for a in rows:
        pc = f" parts={a['parts_correct']}" if parts_mode else ""
        print(f"  {a[key]!s:3} votes={a['success_votes']}/3 content={a['content_votes']}/3 scores={a['scores']}{pc} "
              f"FE={len(a['factual_errors'])} UC={len(a['unsupported_claims'])} PG={len(a['provenance_gaps'])}")
