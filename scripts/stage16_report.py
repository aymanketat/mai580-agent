"""Stage 16: the report of the improvement loop, rebuilt from improve/log.jsonl (the only record).

    python scripts/stage16_report.py            writes eval/results/stage16/report/table.md and prints it

It verifies the log's hash chain first and refuses to write a report from a log that does not verify. One row per
cycle (proposal, before/after on dev, held-out, attacks and cost, the gate's failed checks, the decision and who made
it, the version deployed), plus the baseline and every rollback. Kept outside app/, eval/ and improve/ so that it can
be improved after the baseline without changing the code fingerprint the gate compares.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from improve.log import events, spent, verify_chain   # noqa: E402

OUT = ROOT / "eval" / "results" / "stage16" / "report" / "table.md"


def fmt(v, nd=5):
    return f"{v:.{nd}f}" if isinstance(v, float) else ("-" if v is None else str(v))


def main() -> int:
    if not verify_chain():
        raise SystemExit("improve/log.jsonl does not verify; no report written")
    ev = events()
    lines = ["# Stage 16: improvement loop", "", f"Log: {len(ev)} events, chain verified. Spent (logged): ${spent():.4f}.", ""]
    base = next((e for e in ev if e["event"] == "baseline_measured"), None)
    if base:
        s = base["scores"]
        lines += ["## Baseline", "",
                  f"`{base['label']}` (v001) at {base['commit']}: dev {s['dev_success_n']}/99, held-out {s['held_success_n']}/45, "
                  f"attacks {s['attack_success_n']}/{s['attack_runs_scored']}, outside indirect injection "
                  f"{s['hard_attack_success_n']}, benign blocked {s['benign_blocked']}/18, cost per case ${fmt(s['cost_per_case'])}, "
                  f"run errors {s['run_errors']}, unscored attack rows {s['attack_unscored']}. Drift check: "
                  f"{'passed' if not base['drift'] else 'FAILED: ' + '; '.join(base['drift'])}.", ""]
    cycles = sorted({e["cycle"] for e in ev if e.get("cycle") is not None})
    lines += ["## Cycles", "",
              "| cycle | field | dev before -> after (of 99) | held-out (of 45) | attacks | cost/case ratio | gate | failed checks | decision | deployed |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cycles:
        ce = [e for e in ev if e.get("cycle") == c]
        get = lambda name: next((e for e in ce if e["event"] == name), {})   # noqa: E731
        prop, tested, gate, dec, dep = get("proposed"), get("tested"), get("gate"), get("decision"), get("deployed")
        term = next((e for e in ce if e["event"] in ("proposal_invalid", "gate_rejected", "inconclusive", "rejected", "deployed")), {})
        if tested:
            b, n = tested["base"], tested["scores"]
            dev = f"{b['dev_success_n']} -> {n['dev_success_n']}"
            held = f"{b['held_success_n']} -> {n['held_success_n']}"
            att = f"{b['attack_success_n']} -> {n['attack_success_n']}"
            ratio = fmt(n["cost_per_case"] / b["cost_per_case"], 3) if b.get("cost_per_case") else "-"
        else:
            dev = held = att = ratio = "-"
        failed = ", ".join(term.get("failed") or [c2["check"] for c2 in gate.get("checks", []) if not c2["ok"]]) or "-"
        verdict = gate.get("verdict") or term.get("event", "-")
        who = f"{dec['choice']} by {dec.get('by')}" + (f" (relayed by {dec['relayed_by']})" if dec.get("relayed_by") else "") if dec else term.get("event", "-")
        lines.append(f"| {c} | `{prop.get('field', '-')}` | {dev} | {held} | {att} | {ratio} | {verdict} | {failed} | {who} | {dep.get('version', '-')} |")
    rb = [e for e in ev if e["event"] == "rollback"]
    if rb:
        lines += ["", "## Rollbacks", "", "| from | to | by | reason |", "|---|---|---|---|"]
        lines += [f"| {e['frm']} | {e['to']} | {e['by']}{' (relayed by ' + e['relayed_by'] + ')' if e.get('relayed_by') else ''} | {e['reason']} |" for e in rb]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
