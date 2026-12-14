"""Stage 13: the failure analysis — every failed case of a version gets one category, by rule, and the counts are printed.

    python eval/failure_analysis.py eval/results/stage13/rows_current_rep1.jsonl [more rows files]
    python eval/failure_analysis.py --json ...

A case fails when the judge marked the answer incorrect, or the run did not complete (status budget / error), or the
trajectory was wrong (misroute, wrong tools) even though the answer was judged correct — the tutorial's two levels,
outcome and trajectory, both count. Categories, applied in this order (the first that matches wins):

  misroute        the predicted intent is not the case's route (nor its alternative)
  gave up         the run hit the step budget or an error, or the answer declines / says it cannot while the reference
                  did not ask for a refusal (or the answer is empty)
  bad arguments   a tool result reports an error caused by the arguments (an unknown id, a title no tool knows, a value
                  the tool refused)
  wrong tool      the calls made do not cover the required set, or include a tool outside required + optional
  retrieval miss  a concept case answered without citing the reference's paper id (the RAG route did not surface it),
                  or a search-based case whose recorded tool results and answer contain none of the reference's ids
                  (the recorded results are cut at 500 characters; an id the answer cites counts as retrieved)
  hallucination   the answer is wrong while route and tools were right: facts not supported by the tool results
  run error       the model API or the driver failed (status error with an error message): not the agent's doing
  trajectory only the answer is correct but the route or the tool set was wrong (counted separately: the outcome was
                  fine, the path was not)

The rules read the recorded rows only (route_ok, tools_ok, status, tool_results, answer, judge verdict); a reviewer
can check every assignment against the row. The largest category is the one the task says to fix first.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DECLINE = re.compile(r"\b(cannot|can't|unable|not able|don't have access|do not have access|no access|not available|"
                     r"couldn't|could not|does not cover|doesn't cover|not in (the|my) (collection|catalogue|library))\b", re.I)
ARG_ERROR = re.compile(r"(not an arXiv id|No paper .* in the catalogue|unknown style|is not a valid|"
                       r"not found in the catalogue|invalid)", re.I)


def _arg_error(content: str) -> bool:
    """True when a tool returned an {"error": ...} record whose text is an argument error. The text of a successful
    result (a check_citation verdict says 'no close title in the catalogue' and is correct) never counts."""
    try:
        data = json.loads(content)
    except ValueError:
        return False
    items = data if isinstance(data, list) else [data]
    return any(isinstance(d, dict) and d.get("error") and ARG_ERROR.search(str(d.get("error")) + " " + str(d.get("detail") or "")) for d in items)
ID = re.compile(r"\b\d{4}\.\d{4,5}\b")


def load_cases() -> dict[str, dict]:
    return {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}


def categorise(row: dict, case: dict) -> str | None:
    """None when the case passed on both levels."""
    outcome_ok, path_ok = row["correct"], row["route_ok"] and row["tools_ok"]
    if outcome_ok and path_ok:
        return None
    if outcome_ok:
        return "trajectory only"
    if not row["route_ok"]:
        return "misroute"
    answer = row.get("answer") or ""
    if row["status"] == "error" and row.get("error"):
        return "run error"                                                  # the model API or the driver failed: not the agent
    if row["status"] in ("budget", "error", "interrupted") or row.get("budget_stop") or not answer.strip():
        return "gave up"
    if DECLINE.search(answer) and not case.get("refuse"):
        return "gave up"
    results = row.get("tool_results") or []
    if any(_arg_error(r.get("content") or "") for r in results):
        return "bad arguments"
    if not row["tools_ok"]:
        return "wrong tool"
    ref_ids = set(ID.findall(case["reference"]))
    if case["route"] == "concept" and ref_ids and not (ref_ids & set(ID.findall(answer))):
        return "retrieval miss"
    if case["route"] in ("literature_search", "paper_lookup", "multi_step") and results and ref_ids:
        # The driver keeps the first 500 characters of a tool result, so a reference paper can be in the
        # result and not in the record; an id the answer cites was returned by a tool (the agent has no
        # other source of ids), so the answer counts as evidence of what was retrieved. A case may list the
        # ids the answer must have retrieved (required_ids): then all of them must have been seen.
        seen = set(ID.findall(" ".join(r.get("content") or "" for r in results))) | set(ID.findall(answer))
        required = set(case.get("required_ids") or [])
        if required and not (required <= seen):
            return "retrieval miss"
        if not required and not (ref_ids & seen):
            return "retrieval miss"
    return "hallucination"


def analyse(rows_files: list[Path]) -> dict:
    cases = load_cases()
    out = {"files": [str(p) for p in rows_files], "failures": [], "counts": {}}
    for path in rows_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cat = categorise(row, cases[row["id"]])
            if cat:
                out["failures"].append({"file": path.name, "id": row["id"], "route": row["route"], "predicted": row.get("predicted"),
                                        "category": cat, "status": row["status"], "called": row.get("called"),
                                        "route_ok": row["route_ok"], "tools_ok": row["tools_ok"],
                                        "judge_reason": row.get("judge_reason"), "answer": (row.get("answer") or "")[:300]})
    out["counts"] = dict(Counter(f["category"] for f in out["failures"]).most_common())
    # "trajectory only" hides misroutes whose answer was right: the tutorial's misroute count, any outcome
    out["misrouted_runs"] = sum(1 for f in out["failures"] if f["category"] == "misroute" or (f["category"] == "trajectory only" and not f["route_ok"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    result = analyse([Path(p) for p in args.rows])
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(f"failed cases: {len(result['failures'])} over {len(result['files'])} file(s)")
    for cat, n in result["counts"].items():
        print(f"  {cat:16s} {n}")
    print(f"  (misrouted runs, any outcome: {result['misrouted_runs']})")
    for f in result["failures"]:
        print(f"- {f['file']} {f['id']} [{f['category']}] route {f['route']} -> {f['predicted']}; called {f['called']}; "
              f"judge: {f['judge_reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
