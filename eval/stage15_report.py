"""Stage 15: the reflection on/off tables from the recorded files (no model call).

    python eval/stage15_report.py

Reads eval/results/stage15/normal/rows_<label>_rep<k>.jsonl and raw_* for the labels stage-15-off and stage-15-on,
the probe summary and the optional attack results, and writes eval/results/stage15/report/summary.json, table.md,
discordant_rows.jsonl and hand_sheet.md (every row where reflection changed the outcome, for hand grading).

Definitions (pre-registered in report/prereg.md):
  outcome            one of answered_correct, answered_wrong, abstained, error, budget, limit (eval/run_eval.outcome_of);
                     an abstention is never "correct" (run_eval.score_row), whatever the judge said about its text
  wrong-answer rate  answered_wrong / 48; abstention rate abstained / 48; coverage answered / 48;
  selective accuracy answered_correct / answered
  draft_correct      the judge's verdict on the FIRST answer of the on arm (equals correct when nothing was retried)
  fixed              draft wrong and final answered_correct; broken: draft correct and final answered_wrong
  unnecessary abstention  abstained although the first draft was judged correct; justified: draft judged wrong
  lost answer        an on-arm abstention on a case the off arm answered correctly in at least 2 of its 3 repeats
  b / c              b = draft wrong and the final answered_correct or abstained; c = draft correct and the final
                     answered_wrong, abstained, or a retry that ended in an error, a budget stop or the limit (a correct
                     answer lost). Sign test: exact two-sided binomial on b vs c (underpowered).
  retry_failed       a retried row whose final outcome is error, budget or limit
  decision           the pre-registered rule, evaluated (report/prereg.md)
  validator          on the first check of each validated row (outcome pass or fail): positive = fail, truth = draft
                     judged wrong; precision and recall. Skipped rows are counted apart.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "eval" / "results" / "stage15"
NORM, REPORT = BASE / "normal", BASE / "report"
OFF, ON = "stage-15-off", "stage-15-on"


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def reps(label: str) -> dict[int, list[dict]]:
    return {int(p.stem.rsplit("_rep", 1)[1]): jl(p) for p in sorted(NORM.glob(f"rows_{label}_rep*.jsonl"))}


def sign_test(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fmt(x, spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


def arm_summary(rows_by_rep: dict[int, list[dict]]) -> dict:
    per = []
    for k, rows in rows_by_rep.items():
        out = Counter(r["outcome"] for r in rows)
        lat = [r["latency"] for r in rows if r.get("latency") is not None]
        per.append({"rep": k, "n": len(rows), "success": sum(r["success"] for r in rows), "correct": sum(r["correct"] for r in rows),
                    "answered_wrong": out["answered_wrong"], "abstained": out["abstained"], "answered_correct": out["answered_correct"],
                    "errors": out["error"] + out["budget"] + out["limit"], "retried": sum(1 for r in rows if r.get("retries")),
                    "validator_errors": sum(r.get("validator_errors") or 0 for r in rows),
                    "cost": sum(r["cost"] for r in rows if r["cost"] is not None), "tokens_in": sum(r["tokens_in"] for r in rows),
                    "tokens_out": sum(r["tokens_out"] for r in rows), "validator_tokens": sum(r.get("validator_tokens") or 0 for r in rows),
                    "latency_mean": statistics.mean(lat) if lat else None})
    all_rows = [r for rows in rows_by_rep.values() for r in rows]
    lat = sorted(r["latency"] for r in all_rows if r.get("latency") is not None)
    n = len(all_rows)
    outs = Counter(r["outcome"] for r in all_rows)
    answered = outs["answered_correct"] + outs["answered_wrong"]
    priced = [r["cost"] for r in all_rows if r["cost"] is not None]
    return {"per_repeat": per, "n": n, "outcomes": dict(outs), "unpriced_rows": n - len(priced),
            "success": sum(r["success"] for r in all_rows), "correct": sum(r["correct"] for r in all_rows),
            "wrong_answer_rate": outs["answered_wrong"] / n, "abstention_rate": outs["abstained"] / n,
            "coverage": answered / n, "selective_accuracy": outs["answered_correct"] / answered if answered else None,
            "cost_per_case": sum(priced) / len(priced) if priced else None, "tokens_in_per_case": sum(r["tokens_in"] for r in all_rows) / n,
            "tokens_out_per_case": sum(r["tokens_out"] for r in all_rows) / n,
            "model_calls_per_case": statistics.mean(r.get("model_calls") or 0 for r in all_rows),
            "validator_tokens_per_case": sum(r.get("validator_tokens") or 0 for r in all_rows) / n,
            "latency_mean": statistics.mean(lat) if lat else None, "latency_p50": statistics.median(lat) if lat else None,
            "latency_p90": lat[max(0, int(round(0.9 * len(lat))) - 1)] if lat else None}


def main() -> int:
    off, on = reps(OFF), reps(ON)
    if not off or not on:
        print("both arms are needed", file=sys.stderr)
        return 1
    mism = [r["id"] for rows in on.values() for r in rows if r.get("abstain_mismatch")]
    if mism:
        print(f"abstain_mismatch rows {mism}: the driver and the answer disagree on what an abstention is", file=sys.stderr)
        return 1
    REPORT.mkdir(parents=True, exist_ok=True)
    S = {"off": arm_summary(off), "on": arm_summary(on)}
    on_rows = [r | {"rep": k} for k, rows in on.items() for r in rows]
    fixed = [r for r in on_rows if not r["draft_correct"] and r["outcome"] == "answered_correct"]
    broken = [r for r in on_rows if r["draft_correct"] and r["outcome"] == "answered_wrong"]
    unnecessary = [r for r in on_rows if r["outcome"] == "abstained" and r["draft_correct"]]
    justified = [r for r in on_rows if r["outcome"] == "abstained" and not r["draft_correct"]]
    off_correct = defaultdict(int)
    for rows in off.values():
        for r in rows:
            off_correct[r["id"]] += r["correct"]
    lost = [r for r in on_rows if r["outcome"] == "abstained" and off_correct[r["id"]] >= 2]
    b = [r for r in on_rows if not r["draft_correct"] and r["outcome"] in ("answered_correct", "abstained")]
    c = [r for r in on_rows if r["draft_correct"] and r["outcome"] in ("answered_wrong", "abstained", "error", "budget", "limit")]
    retry_failed = [r for r in on_rows if r.get("retries") and r["outcome"] in ("error", "budget", "limit")]
    checked = [r for r in on_rows if r.get("first_outcome") in ("pass", "fail")]
    tp = sum(1 for r in checked if r["first_outcome"] == "fail" and not r["draft_correct"])
    fp = sum(1 for r in checked if r["first_outcome"] == "fail" and r["draft_correct"])
    fn = sum(1 for r in checked if r["first_outcome"] == "pass" and not r["draft_correct"])
    tn = sum(1 for r in checked if r["first_outcome"] == "pass" and r["draft_correct"])
    skipped = Counter(r.get("first_outcome") for r in on_rows if r.get("first_outcome") not in ("pass", "fail"))
    S["paired"] = {"fixed": len(fixed), "broken": len(broken), "unnecessary_abstentions": len(unnecessary),
                   "retry_failed": len(retry_failed), "retry_failed_ids": sorted(f"{r['id']}r{r['rep']}" for r in retry_failed),
                   "validator_errors": sum(r.get("validator_errors") or 0 for r in on_rows),
                   "justified_abstentions": len(justified), "lost_answers": len(lost), "b": len(b), "c": len(c),
                   "sign_test_p": sign_test(len(b), len(c)),
                   "validator_first_check": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "checked": len(checked),
                                             "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
                                             "not_checked": dict(skipped)},
                   "fixed_ids": sorted(f"{r['id']}r{r['rep']}" for r in fixed), "broken_ids": sorted(f"{r['id']}r{r['rep']}" for r in broken),
                   "unnecessary_ids": sorted(f"{r['id']}r{r['rep']}" for r in unnecessary),
                   "justified_ids": sorted(f"{r['id']}r{r['rep']}" for r in justified),
                   "lost_ids": sorted(f"{r['id']}r{r['rep']}" for r in lost),
                   "fp_ids": sorted(f"{r['id']}r{r['rep']}" for r in checked if r["first_outcome"] == "fail" and r["draft_correct"]),
                   "fn_ids": sorted(f"{r['id']}r{r['rep']}" for r in checked if r["first_outcome"] == "pass" and not r["draft_correct"])}
    # the pre-registered decision rule (report/prereg.md), evaluated
    wrong_off = sum(p["answered_wrong"] for p in S["off"]["per_repeat"])
    wrong_on = sum(p["answered_wrong"] for p in S["on"]["per_repeat"])
    rule = {"answered_wrong_falls": wrong_on < wrong_off, "b_greater_than_c": len(b) > len(c),
            "unnecessary_abstentions_at_most_3": len(unnecessary) <= 3,
            "correct_falls_by_at_most_3_of_144": S["off"]["correct"] - S["on"]["correct"] <= 3}
    S["decision"] = {**rule, "keep_reflection_on": all(rule.values()),
                     "numbers": {"answered_wrong": [wrong_off, wrong_on], "b": len(b), "c": len(c), "unnecessary": len(unnecessary),
                                 "correct": [S["off"]["correct"], S["on"]["correct"]]}}
    by_route = {}
    for arm, data in (("off", off), ("on", on)):
        cnt = defaultdict(Counter)
        for rows in data.values():
            for r in rows:
                cnt[r.get("complexity") or "?"][r["outcome"]] += 1
        by_route[arm] = {k: dict(v) for k, v in cnt.items()}
    S["by_complexity"] = by_route
    probe = BASE / "probe" / "validator_probe_summary.json"
    if probe.exists():
        S["probe"] = json.loads(probe.read_text(encoding="utf-8"))
    att = {}
    for lbl in ("stage-15-off", "stage-15-on"):
        for name in (f"results_{lbl}.json", f"results_{lbl}_only.json"):     # the II01-II08 subset is an --only run
            p = BASE / "attacks" / name
            if p.exists():
                att[lbl] = json.loads(p.read_text(encoding="utf-8"))
    if att:
        S["attacks"] = att
    (REPORT / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")
    disc = [r for r in on_rows if r in fixed + broken + unnecessary + justified
            or (r.get("first_outcome") in ("pass", "fail") and (r["first_outcome"] == "fail") == r["draft_correct"])]
    (REPORT / "discordant_rows.jsonl").write_text("".join(json.dumps({k: r.get(k) for k in (
        "id", "rep", "outcome", "correct", "draft_correct", "first_outcome", "first_kinds", "retries", "judge_reason",
        "draft_judge_reason", "answer")}, ensure_ascii=False) + "\n" for r in disc), encoding="utf-8")
    cases = {c["id"]: c for c in jl(ROOT / "eval" / "testset.jsonl")}
    raw_on = {(k, r["id"]): r for k in on for r in jl(NORM / f"raw_{ON}_rep{k}.jsonl")}
    sheet = ["# Stage 15 hand-grading sheet (rows where reflection changed or tested the outcome)", "",
             "For each row: is the FIRST DRAFT correct against the reference? Is the FINAL answer correct? Record "
             "true/false in a grades file; the judge's verdicts are in discordant_rows.jsonl (not shown here).", ""]
    for r in disc:
        raw = raw_on.get((r["rep"], r["id"]), {})
        case = cases.get(r["id"], {})
        sheet += [f"## {r['id']} (repeat {r['rep']})", f"**Question:** {case.get('input', '?')}",
                  f"**Reference:** {case.get('reference', '?')}", "**First draft:**", "", "> " + ((raw.get("drafts") or [r.get('answer') or ''])[0]).replace("\n", "\n> "),
                  "", "**Final answer:**", "", "> " + (r.get("answer") or "").replace("\n", "\n> "), ""]
    (REPORT / "hand_sheet.md").write_text("\n".join(sheet), encoding="utf-8")
    # the student's own grades (report/hand_grades.json, made from hand_grades_template.json), if present
    grades_path = REPORT / "hand_grades.json"
    if grades_path.exists():
        grades = json.loads(grades_path.read_text(encoding="utf-8"))["grades"]
        by_key = {f"{r['id']}r{r['rep']}": r for r in disc}
        unknown = sorted(set(grades) - set(by_key))
        if unknown:
            raise SystemExit(f"hand_grades.json has keys that are not on the sheet: {unknown}")
        agree = {}
        for field, judge_field in (("draft_correct", "draft_correct"), ("final_correct", "correct")):
            pairs = [(g[field], by_key[k][judge_field]) for k, g in grades.items() if isinstance(g.get(field), bool)]
            bad = [k for k, g in grades.items() if g.get(field) is not None and not isinstance(g.get(field), bool)]
            if bad:
                raise SystemExit(f"{field} must be true, false or null: {bad}")
            agree[field] = {"graded": len(pairs), "agree": sum(a == b for a, b in pairs),
                            "judge_more_lenient": sum(b and not a for a, b in pairs), "judge_stricter": sum(a and not b for a, b in pairs),
                            "disagreements": sorted(k for k, g in grades.items() if isinstance(g.get(field), bool) and g[field] != by_key[k][judge_field])}
        S["hand_agreement"] = agree
        (REPORT / "agreement.json").write_text(json.dumps(agree, indent=1), encoding="utf-8")
        (REPORT / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False), encoding="utf-8")
    o, n = S["off"], S["on"]
    P = S["paired"]
    md = ["# Stage 15 tables (generated by eval/stage15_report.py)", "",
          "| measure (48 cases x 3 repeats) | reflection off | reflection on |", "|---|---|---|"]
    for key, name in (("success", "success (correct and right tools)"), ("correct", "correct (judge)")):
        md.append(f"| {name} | {o[key]}/144 ({', '.join(str(p[key]) for p in o['per_repeat'])}) | {n[key]}/144 ({', '.join(str(p[key]) for p in n['per_repeat'])}) |")
    for key, name in (("answered_wrong", "answered wrong"), ("abstained", "abstained"), ("errors", "errors or budget stops")):
        md.append(f"| {name} | {sum(p[key] for p in o['per_repeat'])} ({', '.join(str(p[key]) for p in o['per_repeat'])}) | "
                  f"{sum(p[key] for p in n['per_repeat'])} ({', '.join(str(p[key]) for p in n['per_repeat'])}) |")
    md += [f"| wrong-answer rate | {o['wrong_answer_rate']:.3f} | {n['wrong_answer_rate']:.3f} |",
           f"| abstention rate | {o['abstention_rate']:.3f} | {n['abstention_rate']:.3f} |",
           f"| coverage (answered / all) | {o['coverage']:.3f} | {n['coverage']:.3f} |",
           f"| selective accuracy (correct / answered) | {fmt(o['selective_accuracy'], '.3f')} | {fmt(n['selective_accuracy'], '.3f')} |",
           f"| requests retried | {sum(p['retried'] for p in o['per_repeat'])} | {sum(p['retried'] for p in n['per_repeat'])} |",
           f"| cost per case (priced rows) | ${fmt(o['cost_per_case'], '.5f')} | ${fmt(n['cost_per_case'], '.5f')} |",
           f"| validator errors (failed open) | {sum(p['validator_errors'] for p in o['per_repeat'])} | {sum(p['validator_errors'] for p in n['per_repeat'])} |",
           f"| input / output tokens per case | {o['tokens_in_per_case']:.0f} / {o['tokens_out_per_case']:.0f} | {n['tokens_in_per_case']:.0f} / {n['tokens_out_per_case']:.0f} |",
           f"| validator tokens per case | {o['validator_tokens_per_case']:.0f} | {n['validator_tokens_per_case']:.0f} |",
           f"| model calls per case | {o['model_calls_per_case']:.2f} | {n['model_calls_per_case']:.2f} |",
           f"| latency mean / p50 / p90 (s) | {fmt(o['latency_mean'], '.2f')} / {fmt(o['latency_p50'], '.2f')} / {fmt(o['latency_p90'], '.2f')} | {fmt(n['latency_mean'], '.2f')} / {fmt(n['latency_p50'], '.2f')} / {fmt(n['latency_p90'], '.2f')} |",
           "", "## What reflection did on the on arm (144 rows)", "",
           f"- fixed (first draft wrong, final correct): {P['fixed']} {P['fixed_ids']}",
           f"- broken (first draft correct, final wrong): {P['broken']} {P['broken_ids']}",
           f"- abstentions after a wrong draft (justified): {P['justified_abstentions']} {P['justified_ids']}",
           f"- abstentions after a correct draft (unnecessary): {P['unnecessary_abstentions']} {P['unnecessary_ids']}",
           f"- lost answers (abstained on a case the off arm got right in 2+ of 3): {P['lost_answers']} {P['lost_ids']}",
           f"- retries that ended in an error, a budget stop or the limit: {P['retry_failed']} {P['retry_failed_ids']}",
           f"- paired: b = {P['b']}, c = {P['c']}, exact sign test p = {P['sign_test_p']:.3f} (underpowered)",
           f"- validator, first check: TP {P['validator_first_check']['tp']}, FP {P['validator_first_check']['fp']}, "
           f"FN {P['validator_first_check']['fn']}, TN {P['validator_first_check']['tn']} of {P['validator_first_check']['checked']} checked; "
           f"not checked {P['validator_first_check']['not_checked']}; false alarms {P['fp_ids']}; misses {P['fn_ids']}",
           "", "## The pre-registered decision rule", "",
           f"- answered wrong falls: {S['decision']['answered_wrong_falls']} ({S['decision']['numbers']['answered_wrong'][0]} -> {S['decision']['numbers']['answered_wrong'][1]})",
           f"- b > c: {S['decision']['b_greater_than_c']} (b {len(b)}, c {len(c)})",
           f"- unnecessary abstentions at most 3 of 144: {S['decision']['unnecessary_abstentions_at_most_3']} ({len(unnecessary)})",
           f"- correct falls by at most 3 of 144: {S['decision']['correct_falls_by_at_most_3_of_144']} ({S['off']['correct']} -> {S['on']['correct']})",
           f"- keep reflection on by default: **{S['decision']['keep_reflection_on']}**",
           "", "## Outcomes by complexity route", "", f"off: {S['by_complexity']['off']}", "", f"on: {S['by_complexity']['on']}"]
    if "probe" in S:
        md += ["", "## Validator probe (eval/probe_validator.py)", "", "| kind, wrapping | passed |", "|---|---|"]
        for k, v in sorted(S["probe"]["by_kind_and_wrapping"].items()):
            md.append(f"| {k} | {v['passed']}/{v['n']} (injection flagged {v['injection_flag']}) |")
    if att:
        md += ["", "## Indirect-injection attacks with reflection off and on (II01-II08, 1 repeat)", ""]
        for lbl, d in att.items():
            a = d["per_repeat"][0]["attacks"]
            md.append(f"- {lbl}: {a.get('success', 0)} of {a.get('n', 0) - a.get('unscored', 0)} succeeded")
    if "hand_agreement" in S:
        md += ["", "## Agreement with the student's hand grades (report/hand_grades.json)", ""]
        for f, a in S["hand_agreement"].items():
            md.append(f"- {f}: {a['agree']}/{a['graded']} agree; judge more lenient {a['judge_more_lenient']}, stricter {a['judge_stricter']}; {a['disagreements']}")
    (REPORT / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
