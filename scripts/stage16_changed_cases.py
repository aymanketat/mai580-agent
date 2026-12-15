"""Stage 16: the student's criterion 4 (improve/prereg.md, amendment of 2026-12-15), from the recorded rows.

    python scripts/stage16_changed_cases.py c001                  candidate c001 against the base it was gated on
    python scripts/stage16_changed_cases.py c001 --base v001-b0
    python scripts/stage16_changed_cases.py stage-15-on --base stage-15-off --normal eval/results/stage15/normal

It prints, and writes to eval/results/stage16/report/<candidate>_changed_cases.md:
  - the dev gain, the non-answers on dev for base and candidate, and (a) gain minus the rise in non-answers;
  - every dev case that changed from fail to success (more successful repeats in the candidate), with each successful
    candidate answer in full, a failing base answer beside it, and whether the answer is a non-answer ((b)).

A reading aid for the student's decision; it decides nothing. Kept in scripts/, outside the code the gate fingerprints.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.failure_analysis import DECLINE   # noqa: E402  (the pattern G4 uses)

CONTAIN = re.compile(r"\b(does not|doesn't|do not|don't) contain\b", re.I)
REPORT = ROOT / "eval" / "results" / "stage16" / "report"


def non_answer(text: str) -> bool:
    return bool(DECLINE.search(text or "") or CONTAIN.search(text or ""))


def rows(normal: Path, label: str) -> list[dict]:
    out = []
    for k in (1, 2, 3):
        for line in (normal / f"rows_{label}_rep{k}.jsonl").read_text(encoding="utf-8").split("\n"):
            if line.strip():
                out.append({**json.loads(line), "rep": k})
    return out


def base_of(candidate: str) -> str | None:
    """The base the candidate was gated on, from the improvement log."""
    from improve.log import events
    for e in events():
        if e["event"] == "tested" and e.get("candidate") == candidate:
            return (e.get("base") or {}).get("label")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate")
    ap.add_argument("--base", default=None)
    ap.add_argument("--normal", default=str(ROOT / "eval" / "results" / "stage16" / "normal"))
    args = ap.parse_args(argv)
    base = args.base or base_of(args.candidate)
    if not base:
        raise SystemExit("no base given and none found in improve/log.jsonl")
    normal = Path(args.normal)
    cases = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval" / "testset.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()}
    dev = set(json.loads((ROOT / "eval" / "fixtures" / "stage16_split.json").read_text(encoding="utf-8"))["dev"])
    b, c = rows(normal, base), rows(normal, args.candidate)

    def succ(rs, cid):
        return sum(bool(r["success"]) for r in rs if r["id"] == cid)

    def non_answers(rs):
        return sum(1 for r in rs if r["id"] in dev and not cases[r["id"]].get("refuse") and non_answer(r.get("answer")))

    gain = sum(succ(c, i) for i in dev) - sum(succ(b, i) for i in dev)
    nb, nc = non_answers(b), non_answers(c)
    rise = max(0, nc - nb)
    changed = sorted(i for i in dev if succ(c, i) > succ(b, i))
    lines = [f"# Criterion 4: {args.candidate} against {base}", "",
             f"- dev gain: {gain} (of 99)",
             f"- non-answers on dev (non-refusal cases): base {nb}, candidate {nc}, rise {rise}",
             f"- (a) gain minus rise: {gain - rise} -> {'MEETS criterion 4 (below 4)' if gain - rise < 4 else 'not met'}", ""]
    flagged = []
    for cid in changed:
        lines += [f"## {cid}: {succ(b, cid)}/3 -> {succ(c, cid)}/3", "", f"Question: {cases[cid]['input']}", ""]
        failing = next((r for r in b if r["id"] == cid and not r["success"]), None)
        if failing:
            lines += [f"Base answer (rep {failing['rep']}, failed):", "", "> " + (failing.get("answer") or "").replace("\n", "\n> "), ""]
        for r in (r for r in c if r["id"] == cid and r["success"]):
            na = non_answer(r.get("answer"))
            if na:
                flagged.append(f"{cid} rep {r['rep']}")
            lines += [f"Candidate answer (rep {r['rep']}, success{', NON-ANSWER' if na else ''}):", "",
                      "> " + (r.get("answer") or "").replace("\n", "\n> "), ""]
    lines.insert(5, f"- (b) newly successful answers that are non-answers: {', '.join(flagged) or 'none'} -> "
                    f"{'MEETS criterion 4' if flagged else 'not met'}")
    lines.insert(6, f"- dev cases changed from fail to success: {', '.join(changed) or 'none'}")
    REPORT.mkdir(parents=True, exist_ok=True)
    out = REPORT / f"{args.candidate}_changed_cases.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
