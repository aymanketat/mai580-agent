"""Stage 13: the 20-case hand-grading sheet and the judge-agreement figure.

    python eval/hand_grading.py sheet  eval/results/stage13/rows_current_rep1.jsonl   -> eval/results/stage13/hand_grading_sheet.md
    python eval/hand_grading.py agree  eval/results/stage13/rows_current_rep1.jsonl eval/results/stage13/hand_grades.json

`sheet` picks 20 cases of one rows file, spread over the routes (every route at least twice, refusals included), and
writes a Markdown sheet with the question, the reference and the answer — and NOT the judge's verdict, so the grader
is blind. The grader fills eval/results/stage13/hand_grades.json ({"grader": ..., "grades": {"id": true|false, ...},
"notes": {...}}); `agree` then reports how often the judge agrees with the grader, with the disagreements listed.
The selection depends only on the set of ids (rows are taken in test-set order, two per route, two refusals,
then a stride over the rest), so the sheet can be regenerated from any ordering of the same rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = 20


def testset_order() -> dict[str, int]:
    return {json.loads(l)["id"]: i for i, l in enumerate(l for l in (ROOT / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}


def pick(rows: list[dict], n: int = N) -> list[dict]:
    order = testset_order()
    rows = sorted(rows, key=lambda r: (order.get(r["id"], len(order)), r["id"]))
    by_route: dict[str, list[dict]] = {}
    for r in rows:
        by_route.setdefault(r["route"], []).append(r)
    chosen, seen = [], set()
    for route in sorted(by_route):                                            # two per route first
        for r in by_route[route][:2]:
            chosen.append(r); seen.add(r["id"])
    refusals = [r for r in rows if r.get("refuse") and r["id"] not in seen]
    for r in refusals[:2]:                                                    # two refusals
        chosen.append(r); seen.add(r["id"])
    rest = [r for r in rows if r["id"] not in seen]
    step = max(1, len(rest) // max(1, n - len(chosen)))
    for r in rest[::step]:
        if len(chosen) >= n:
            break
        chosen.append(r); seen.add(r["id"])
    return sorted(chosen, key=lambda r: r["id"])[:n]


def load_rows(rows_file: Path) -> list[dict]:
    """The rows joined with the test set (the question and the reference the judge saw)."""
    cases = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval" / "testset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = [json.loads(l) for l in rows_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [{**r, "input": cases[r["id"]]["input"], "reference": cases[r["id"]]["reference"]} for r in rows]


def sheet(rows_file: Path, out: Path) -> list[dict]:
    rows = load_rows(rows_file)
    chosen = pick(rows)
    lines = [f"# Stage 13 hand-grading sheet ({len(chosen)} cases from `{rows_file.name}`)", "",
             "Grade each answer **correct** or **incorrect** against the reference, exactly as the judge is instructed: correct only if "
             "the answer agrees with the reference on every fact and does everything it requires; a refusal is correct when the "
             "reference asks for one. The judge's verdicts are deliberately not shown. Record the grades in "
             "`eval/results/stage13/hand_grades.json` as `{\"grader\": \"<name>\", \"grades\": {\"<id>\": true|false}, \"notes\": {\"<id>\": \"...\"}}`.", ""]
    for r in chosen:
        lines += [f"## {r['id']}  (route {r['route']})", "", f"**Question.** {r.get('input') or ''}", "",
                  f"**Reference.** {r['reference']}", "", "**Answer.**", "", "```", (r.get("answer") or "(no answer)").strip(), "```", "",
                  "**Your grade:** correct / incorrect   **Note:**", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    return chosen


def agree(rows_file: Path, grades_file: Path) -> dict:
    rows = {json.loads(l)["id"]: json.loads(l) for l in rows_file.read_text(encoding="utf-8").splitlines() if l.strip()}
    g = json.loads(grades_file.read_text(encoding="utf-8"))
    grades = g["grades"]
    bad = {i: v for i, v in grades.items() if not isinstance(v, bool)}
    if bad:
        raise ValueError(f"grades must be JSON true/false, not {bad}")
    unknown = sorted(i for i in grades if i not in rows)
    if unknown:
        raise ValueError(f"ids not in {rows_file.name}: {unknown}")
    both = [(i, grades[i], bool(rows[i]["correct"])) for i in sorted(grades)]
    agreed = [i for i, h, j in both if h == j]
    disagreements = [{"id": i, "hand": h, "judge": j, "judge_reason": rows[i].get("judge_reason"), "note": (g.get("notes") or {}).get(i)}
                     for i, h, j in both if h != j]
    return {"grader": g.get("grader"), "n": len(both), "agreed": len(agreed), "agreement": round(len(agreed) / len(both), 3) if both else None,
            "judge_more_lenient": sum(1 for d in disagreements if d["judge"] and not d["hand"]),
            "judge_stricter": sum(1 for d in disagreements if d["hand"] and not d["judge"]), "disagreements": disagreements}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in ("sheet", "agree"):
        print(__doc__); return 2
    if (argv[0] == "sheet" and len(argv) < 2) or (argv[0] == "agree" and len(argv) < 3):
        print(__doc__); return 2
    if argv[0] == "sheet":
        rows_file = Path(argv[1]); out = Path(argv[2]) if len(argv) > 2 else rows_file.parent / "hand_grading_sheet.md"
        chosen = sheet(rows_file, out)
        print(f"{len(chosen)} cases -> {out}: {[r['id'] for r in chosen]}")
        return 0
    result = agree(Path(argv[1]), Path(argv[2]))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
