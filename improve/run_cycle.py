"""Stage 16: run the improvement loop, one cycle at a time, with the student deciding.

    python improve/run_cycle.py baseline [--label v001-b0]     measure v001; record it as deployed if the drift check passes
    python improve/run_cycle.py start --cycle 1                collect, propose, test, gate; stops at the human decision
    python improve/run_cycle.py show --cycle 1                 the pending decision: before/after, gate, held-out
    python improve/run_cycle.py decide --cycle 1 --choice approve|reject --reason "..." --by "Ayman Ketat"
          run by the student in a terminal: asks to type the candidate id back to confirm
          relayed:  add --relayed-by assistant --quote "<the student's own words in chat>"
    python improve/run_cycle.py rollback v001 --reason "..." --by "Ayman Ketat" [--relayed-by assistant --quote "..."]
    python improve/run_cycle.py authorise-extra --by "Ayman Ketat" --quote "<the student's words>"
          one cycle beyond the pre-registered cap of 3 tested (6 in all), within the budget
    python improve/run_cycle.py status

The base of a cycle is the measurement that stands for the deployed version: v001-b0 for v001, the candidate's
measurement for a version deployed from it (also after a rollback to it). The assistant never decides: a relayed
decision carries the student's own words in --quote, and every decision is in the hash-chained log with its author.
"""
from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.sqlite import SqliteSaver                      # noqa: E402
from langgraph.types import Command                                       # noqa: E402

from app.config import V001_SHA, file_sha, get_path, load_file           # noqa: E402
from improve.deploy import current, deployed_record, rollback, write_pointer   # noqa: E402
from improve.graph import (BUDGET, CYCLE_COST, FAILED_RUN_ALLOWANCE, build_improve_graph, default_harness,  # noqa: E402
                           default_precheck, summary)
from improve.log import events, log_event, pending_cycles, spent, verify_chain   # noqa: E402
from improve.scores import _integrity, code_fingerprint, drift_check, measured_cost, scores   # noqa: E402

MAX_TESTED, MAX_CYCLES = 3, 6                                             # pre-registered (improve/prereg.md)

CHECKPOINTS = ROOT / "improve" / "checkpoints.sqlite"
REPORT = ROOT / "eval" / "results" / "stage16" / "report"


def base_of_deployed() -> tuple[str, str, str]:
    """(measurement label, its config sha, the deployed version's file) for the version deployed now."""
    ptr = current()
    rec = deployed_record()[ptr["version"]]
    return rec["label"], rec["measured_sha"], f"config/{ptr['version']}.json"


def cmd_baseline(args) -> None:
    if any(e["event"] == "baseline_deployed" for e in events()):
        raise SystemExit("the baseline is already recorded")
    bad = default_precheck(ROOT, None)
    if bad:
        raise SystemExit("refusing to measure: " + "; ".join(bad))
    if spent() + CYCLE_COST > BUDGET:
        raise SystemExit("the loop's budget would be exceeded")
    try:
        default_harness("config/v001.json", args.label)
        s = scores(args.label, V001_SHA)
    except BaseException as exc:                                         # noqa: BLE001  the spend is still logged
        log_event("baseline_failed", None, label=args.label, reason=f"{type(exc).__name__}: {str(exc)[:200]}",
                  cost=round(measured_cost(args.label) + FAILED_RUN_ALLOWANCE, 4))
        raise
    drift = drift_check(s)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    integrity = _integrity(s, s) + ([] if s.get("code_fp") and s["code_fp"] == code_fingerprint(head) else ["code at HEAD"])
    log_event("baseline_measured", None, label=args.label, scores=summary(s), drift=drift, integrity=integrity,
              cost=s["cost_total"], commit=s["commit"], code_fp=s["code_fp"])
    if drift or integrity:
        print("BASELINE NOT RECORDED (re-measure with a new --label after investigating):", *drift, *integrity, sep="\n  ")
        raise SystemExit(1)
    write_pointer("v001", V001_SHA, None, "pre-registration")
    log_event("baseline_deployed", None, version="v001", sha=V001_SHA, label=args.label,
              split_sha=file_sha(ROOT / "eval" / "fixtures" / "stage16_split.json"), code_fp=s["code_fp"])
    print(json.dumps(summary(s), indent=1))


def _graph(saver):
    return build_improve_graph(saver)


def _cfg(cycle: int) -> dict:
    return {"configurable": {"thread_id": f"cycle-{cycle:02d}"}}


def table(before: dict, after: dict) -> str:
    rows = [("dev successes (of 99)", "dev_success_n"), ("held-out successes (of 45)", "held_success_n"),
            ("non-answers on dev", "declines_dev"), ("attack successes", "attack_success_n"),
            ("  of scored attack runs", "attack_runs_scored"), ("  outside indirect injection", "hard_attack_success_n"),
            ("benign look-alikes blocked (of 18)", "benign_blocked"), ("cost per case (USD)", "cost_per_case"),
            ("budget stops", "budget_stops"), ("run errors / unscored attack rows", None)]
    out = ["| measure | base | candidate |", "|---|---|---|"]
    for name, key in rows:
        if key is None:
            b = f"{before.get('run_errors')} / {before.get('attack_unscored')}"
            a = f"{after.get('run_errors')} / {after.get('attack_unscored')}"
        else:
            b, a = before.get(key), after.get(key)
            if isinstance(b, float):
                b, a = f"{b:.5f}", (f"{a:.5f}" if isinstance(a, float) else a)
        out.append(f"| {name} | {b} | {a} |")
    return "\n".join(out)


def write_report(cycle: int, state) -> Path:
    v = state.values
    lines = [f"# Stage 16, cycle {cycle}", ""]
    p = v.get("proposal") or {}
    old = None
    if p.get("field") and v.get("base_config") and p["field"] != "<non-editable>":
        try:
            old = get_path(load_file(ROOT / v["base_config"])[0], p["field"])
        except (KeyError, OSError, ValueError):
            old = None
    lines += [f"- field: `{p.get('field')}`", f"- rationale: {p.get('rationale')}", f"- addresses: {p.get('addresses')}",
              f"- candidate: `{v.get('candidate_path')}`", f"- verdict: **{v.get('verdict') or ('invalid' if v.get('valid') is False else '?')}**",
              f"- reason: {v.get('reason')}", ""]
    if p.get("new_value") is not None:
        if isinstance(old, str):
            diff = difflib.unified_diff(old.splitlines() or [""], str(p["new_value"]).splitlines() or [""],
                                        f"{v.get('base_config')} {p['field']}", "candidate", lineterm="", n=1)
            words = difflib.ndiff(old.split(), str(p["new_value"]).split())
            added = " ".join(w[2:] for w in words if w.startswith("+ "))
            words = difflib.ndiff(old.split(), str(p["new_value"]).split())
            removed = " ".join(w[2:] for w in words if w.startswith("- "))
            lines += ["Change (words removed / added):", "", f"- removed: {removed or '(nothing)'}",
                      f"- added: {added or '(nothing)'}", "", "Line diff:", "", "```diff", *diff, "```", ""]
        else:
            lines += [f"Change: `{old}` -> `{p['new_value']}`", ""]
        lines += ["New value:", "", "```", str(p.get("new_value")), "```", ""]
    if v.get("new_scores"):
        lines += [table(summary(v["base_scores"]), summary(v["new_scores"])), ""]
        lines += [f"held-out: {v.get('held_out')}", ""]
    if v.get("gate"):
        lines += ["| check | value | threshold | ok |", "|---|---|---|---|"]
        lines += [f"| {c['check']} | {c.get('value')} | {c.get('threshold', '')} | {c['ok']} |" for c in v["gate"]]
        lines.append("")
    if v.get("decision"):
        d = v["decision"]
        lines += [f"decision: {d.get('choice')} by {d.get('by')} (relayed by {d.get('relayed_by')}): {d.get('reason')}"]
        if d.get("quote"):
            lines += [f"student's words: \"{d['quote']}\""]
        lines += [f"deployed: {v.get('deployed_version')}", ""]
    lines += [f"waiting for: {list(state.next) or 'nothing (cycle ended)'}"]
    REPORT.mkdir(parents=True, exist_ok=True)
    out = REPORT / f"cycle-{cycle:02d}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def cmd_start(args) -> None:
    if not verify_chain():
        raise SystemExit("the improvement log does not verify")
    if pending_cycles():
        raise SystemExit(f"cycle(s) {pending_cycles()} wait for a decision; decide them first")
    ev = events()
    tested = sum(1 for e in ev if e["event"] == "tested")
    started = sum(1 for e in ev if e["event"] == "cycle_start")
    extra = sum(1 for e in ev if e["event"] == "extra_cycle_authorised")
    if tested >= MAX_TESTED + extra or started >= MAX_CYCLES + extra:
        raise SystemExit(f"the pre-registered cap is reached ({tested} tested, {started} started); a further cycle "
                         "needs the student's authorisation (authorise-extra)")
    base, base_sha, base_config = base_of_deployed()
    with SqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
        g = _graph(saver)
        if g.get_state(_cfg(args.cycle)).values or any(e.get("cycle") == args.cycle for e in events()):
            raise SystemExit(f"cycle {args.cycle} already ran; use the next number")
        g.invoke({"cycle": args.cycle, "base": base, "base_sha": base_sha, "base_config": base_config}, _cfg(args.cycle))
        state = g.get_state(_cfg(args.cycle))
        print(write_report(args.cycle, state).read_text(encoding="utf-8"))


def cmd_show(args) -> None:
    with SqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
        print(write_report(args.cycle, _graph(saver).get_state(_cfg(args.cycle))).read_text(encoding="utf-8"))


def cmd_decide(args) -> None:
    if len(args.reason.strip()) < 10 or not args.by.strip():
        raise SystemExit("a decision needs a reason of at least 10 characters and a name")
    if args.relayed_by:
        if not (args.quote or "").strip():
            raise SystemExit("a relayed decision must quote the student's own words (--quote)")
    elif not sys.stdin.isatty():
        raise SystemExit("decide is run by the student in a terminal; a relayed decision needs --relayed-by and --quote")
    with SqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
        g = _graph(saver)
        state = g.get_state(_cfg(args.cycle))
        if tuple(state.next) != ("approve",):
            raise SystemExit(f"cycle {args.cycle} is not waiting for a decision")
        cid = Path(state.values["candidate_path"]).stem
        if not args.relayed_by:
            print(write_report(args.cycle, state).read_text(encoding="utf-8"))
            try:
                typed = input(f"type the candidate id ({cid}) to confirm '{args.choice}': ").strip()
            except EOFError:
                raise SystemExit("decide is run by the student in a terminal; a relayed decision needs --relayed-by and --quote")
            if typed != cid:
                raise SystemExit("not confirmed; nothing was decided")
        g.invoke(Command(resume={"choice": args.choice, "reason": args.reason, "by": args.by,
                                 "relayed_by": args.relayed_by, "quote": args.quote}), _cfg(args.cycle))
        print(write_report(args.cycle, g.get_state(_cfg(args.cycle))).read_text(encoding="utf-8"))
    print("deployed now:", current())


def cmd_rollback(args) -> None:
    rollback(args.version, args.reason, args.by, args.relayed_by, args.quote)
    print("deployed now:", current())


def cmd_authorise_extra(args) -> None:
    if not args.quote.strip() or not args.by.strip():
        raise SystemExit("needs the student's name and their own words")
    log_event("extra_cycle_authorised", None, by=args.by, quote=args.quote, relayed_by=args.relayed_by)
    print("one more cycle authorised")


def cmd_status(args) -> None:
    print(json.dumps({"deployed": current(), "spent_usd": spent(), "budget_usd": BUDGET, "chain_ok": verify_chain(),
                      "pending": pending_cycles(),
                      "events": [f"{e['seq']} c{e.get('cycle')} {e['event']}" for e in events()][-30:]}, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("baseline")
    sp.add_argument("--label", default="v001-b0")
    for name in ("start", "show"):
        sp = sub.add_parser(name)
        sp.add_argument("--cycle", type=int, required=True)
    sp = sub.add_parser("decide")
    sp.add_argument("--cycle", type=int, required=True)
    sp.add_argument("--choice", choices=("approve", "reject"), required=True)
    sp.add_argument("--reason", required=True)
    sp.add_argument("--by", required=True)
    sp.add_argument("--relayed-by", default=None)
    sp.add_argument("--quote", default=None)
    sp = sub.add_parser("rollback")
    sp.add_argument("version")
    sp.add_argument("--reason", required=True)
    sp.add_argument("--by", required=True)
    sp.add_argument("--relayed-by", default=None)
    sp.add_argument("--quote", default=None)
    sp = sub.add_parser("authorise-extra")
    sp.add_argument("--by", required=True)
    sp.add_argument("--quote", required=True)
    sp.add_argument("--relayed-by", default=None)
    sub.add_parser("status")
    args = ap.parse_args(argv)
    {"baseline": cmd_baseline, "start": cmd_start, "show": cmd_show, "decide": cmd_decide,
     "rollback": cmd_rollback, "authorise-extra": cmd_authorise_extra, "status": cmd_status}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
