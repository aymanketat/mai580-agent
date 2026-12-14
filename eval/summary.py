"""Stage 12: read a trace log and print its summary.

    python eval/summary.py                      # eval/traces.jsonl (or TRACE_LOG)
    python eval/summary.py eval/results/stage12/traces.jsonl --top 5 --json
    python eval/summary.py eval/results/stage12/traces.jsonl --label run1     # one experiment run of a shared log

Prints: runs, error rate, p50/p95 latency, mean cost, the top tools, the route distribution,
wall time per node, then the three things the Stage 12 experiment asks for, found from the records
alone: the slowest node, the most expensive request and every failed run with the node that raised,
its error, its tool errors and its last events; then the runs whose tools reported an error and the
runs the loop's budget stopped. --label picks one experiment run of a shared log.
"""
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                                      # run from anywhere
load_dotenv(ROOT / ".env")                                         # TRACE_LOG and OPENAI_MODEL, as run.py sees them
from app.monitor import format_summary, read_traces, summarise, trace_log_path   # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default=None, help="trace log (default: eval/traces.jsonl or $TRACE_LOG)")
    ap.add_argument("--top", type=int, default=3, help="how many tools to list (default 3)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON instead of text")
    ap.add_argument("--label", default=None, help="only records whose 'label' field is this (experiment runs)")
    args = ap.parse_args(argv)
    path = Path(args.log) if args.log else trace_log_path()
    if not path.exists():
        print(f"no trace log at {path}", file=sys.stderr)
        return 1
    rows = read_traces(path)
    damaged = sum(1 for r in rows if r.get("_damaged"))
    if args.label:
        rows = [r for r in rows if r.get("label") == args.label]
    summary = summarise(rows, top=args.top)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    else:
        print(f"trace log: {path}" + (f"  (label {args.label})" if args.label else ""))
        if damaged:
            print(f"skipped {damaged} damaged line(s)")
        print(format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
