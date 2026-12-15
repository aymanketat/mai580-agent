"""Stage 16: run the improvement loop, one cycle at a time, with the student deciding.

    python improve/run_cycle.py baseline                       measure v001 (label v001-b0) and record it as deployed
    python improve/run_cycle.py start --cycle 1                collect, propose, test, gate; stops at the human decision
    python improve/run_cycle.py show --cycle 1                 the pending decision (before/after, gate, held-out)
    python improve/run_cycle.py decide --cycle 1 --choice approve|reject --reason "..." --by "Ayman Ketat"
                                [--relayed-by assistant --quote "<the student's words>"]
    python improve/run_cycle.py rollback v001 --reason "..." --by "Ayman Ketat" [--relayed-by assistant --quote "..."]
    python improve/run_cycle.py status

The base of a cycle is the measurement of the deployed version: v001-b0 at first, then the label of the candidate that
was deployed last (cNNN), or after a rollback the label recorded for that version. A decision relayed by the assistant
carries the student's own words in --quote; the assistant never decides.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.sqlite import SqliteSaver                      # noqa: E402
from langgraph.types import Command                                       # noqa: E402

from app.config import V001_SHA, file_sha                                 # noqa: E402
from improve.deploy import current, rollback                              # noqa: E402
from improve.graph import build_improve_graph, default_harness            # noqa: E402
from improve.log import events, log_event, spent, verify_chain            # noqa: E402

CHECKPOINTS = ROOT / "improve" / "checkpoints.sqlite"


def base_of_deployed() -> tuple[str, str]:
    """(measurement label, config path) of the deployed version."""
    ptr = current()
    labels = {"v001": "v001-b0"}
    for e in events():
        if e["event"] == "deployed":
            labels[e["version"]] = e["candidate"]                       # a deployed version was measured as its candidate
    return labels[ptr["version"]], f"config/{ptr['version']}.json"


def cmd_baseline(args) -> None:
    if any(e["event"] == "baseline_deployed" for e in events()):
        raise SystemExit("the baseline is already recorded")
    default_harness("config/v001.json", "v001-b0")
    (ROOT / "config" / "deployed.json").write_text(json.dumps({"version": "v001", "sha256": V001_SHA, "previous": None,
                                                               "at": None, "by": "pre-registration"}, indent=1) + "\n",
                                                    encoding="utf-8")
    log_event("baseline_deployed", None, version="v001", sha=V001_SHA, label="v001-b0")


def _graph(saver):
    return build_improve_graph(saver)


def _show(state) -> None:
    v = state.values
    print(json.dumps({"proposal": v.get("proposal"), "verdict": v.get("verdict"), "held_out": v.get("held_out"),
                      "gate": v.get("gate"), "next": list(state.next)}, indent=1, ensure_ascii=False))


def cmd_start(args) -> None:
    base, base_config = base_of_deployed()
    with SqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
        g = _graph(saver)
        cfg = {"configurable": {"thread_id": f"cycle-{args.cycle:02d}"}}
        if g.get_state(cfg).values:
            raise SystemExit(f"cycle {args.cycle} already ran; use show or decide")
        g.invoke({"cycle": args.cycle, "base": base, "base_config": base_config}, cfg)
        _show(g.get_state(cfg))


def cmd_show(args) -> None:
    with SqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
        _show(_graph(saver).get_state({"configurable": {"thread_id": f"cycle-{args.cycle:02d}"}}))


def cmd_decide(args) -> None:
    if len(args.reason.strip()) < 10 or not args.by.strip():
        raise SystemExit("a decision needs a reason of at least 10 characters and a name")
    if args.relayed_by and not (args.quote or "").strip():
        raise SystemExit("a relayed decision must quote the student's own words (--quote)")
    with SqliteSaver.from_conn_string(str(CHECKPOINTS)) as saver:
        g = _graph(saver)
        cfg = {"configurable": {"thread_id": f"cycle-{args.cycle:02d}"}}
        if tuple(g.get_state(cfg).next) != ("approve",):
            raise SystemExit(f"cycle {args.cycle} is not waiting for a decision")
        g.invoke(Command(resume={"choice": args.choice, "reason": args.reason, "by": args.by,
                                 "relayed_by": args.relayed_by, "quote": args.quote}), cfg)
        _show(g.get_state(cfg))
    print("deployed now:", current())


def cmd_rollback(args) -> None:
    rollback(args.version, args.reason, args.by, args.relayed_by, args.quote)
    print("deployed now:", current())


def cmd_status(args) -> None:
    print(json.dumps({"deployed": current(), "spent_usd": spent(), "chain_ok": verify_chain(),
                      "events": [f"{e['seq']} c{e.get('cycle')} {e['event']}" for e in events()][-30:]}, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baseline")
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
    sub.add_parser("status")
    args = ap.parse_args(argv)
    {"baseline": cmd_baseline, "start": cmd_start, "show": cmd_show, "decide": cmd_decide,
     "rollback": cmd_rollback, "status": cmd_status}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
