"""Stage 12 experiment: run the 30 Stage 10 requests through the deployed hybrid graph with
run_traced and keep the traces, then read them with eval/summary.py.

    python scripts/trace_experiment.py                         # eval/stage10_requests.jsonl -> eval/results/stage12/traces.jsonl
    python scripts/trace_experiment.py --label failure_probe --requests eval/stage12_probe.jsonl
    python eval/summary.py eval/results/stage12/traces.jsonl

Each request runs on a fresh deployed graph (build_graph(): its own InMemorySaver and InMemoryStore,
so no profile or thread state crosses requests) under the user id --user, so the profile nodes run
and cost what they cost in run.py. meta.json records the commit, the environment flags, the prices
and the request file of every run, and each trace line carries the request id, its labels and the
run label, so a later run of the same requests can be told apart.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv()
from langchain_core.messages import HumanMessage                                     # noqa: E402

from app.graph import RECURSION_LIMIT, build_graph                                   # noqa: E402
from app.monitor import PRICE_DATE, PRICES, run_traced                                # noqa: E402
from app.state import Context                                                        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def rel(path) -> str:
    """A repository-relative POSIX path for meta.json and the console, or the absolute path when outside."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except Exception:                                                                # noqa: BLE001
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--requests", default=str(ROOT / "eval" / "stage10_requests.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "stage12"))
    ap.add_argument("--label", default="run1", help="name of this run inside the log and meta.json")
    ap.add_argument("--user", default="stage12", help="user id for the runtime context ('' = anonymous)")
    ap.add_argument("--only", default=None, help="comma-separated request ids to run")
    args = ap.parse_args(argv)

    out_dir = Path(args.out).resolve()
    log = out_dir / "traces.jsonl"
    requests = [json.loads(l) for l in Path(args.requests).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only:
        keep = [k.strip() for k in args.only.split(",") if k.strip()]
        missing = [k for k in keep if k not in {r.get("id") for r in requests}]
        if missing:
            print(f"--only: no request with id {missing} in {rel(args.requests)}; nothing run", file=sys.stderr)
            return 2
        requests = [r for r in requests if r.get("id") in keep]
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {k: os.getenv(k) for k in ("ARXIV_LIVE", "S2_LIVE", "S2_CACHE_TTL_HOURS", "MAX_HISTORY_MESSAGES")}
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
    meta["runs"].append({"label": args.label, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "commit": git_commit(), "requests": rel(args.requests),
                         "n": len(requests), "user": args.user or None, "env": env, "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                         "prices": PRICES, "price_date": PRICE_DATE, "recursion_limit": RECURSION_LIMIT, "log": rel(log)})
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(requests)} requests -> {rel(log)}  (label {args.label}, commit {meta['runs'][-1]['commit']}, env {env})")

    context = Context(user_id=args.user) if args.user else None
    t0 = time.perf_counter()
    for i, req in enumerate(requests, 1):
        graph = build_graph()                                                        # fresh memory per request
        extra = {"label": args.label, "request_id": req.get("id"), "complexity_expected": req.get("complexity"),
                 "intent_expected": req.get("intent")}
        run = run_traced(graph, {"messages": [HumanMessage(req["text"])]},
                         {"configurable": {"thread_id": f"{args.label}-{req.get('id', i)}"}, "recursion_limit": RECURSION_LIMIT},
                         context=context, log=log, extra=extra)
        tools = ", ".join(c["name"] for c in run["tool_calls"]) or "-"
        flag = "" if run["status"] == "ok" else f"  <- {run['status']}"
        print(f"{i:2d}/{len(requests)} {req.get('id', '?'):4s} {run['status']:11s} {run['route']['architecture'] or '?':13s} "
              f"{run['latency_s']:6.1f}s ${run['cost_usd'] or 0:.4f} in={run['tokens_in']:6d} out={run['tokens_out']:5d} tools: {tools}{flag}")
    print(f"done in {time.perf_counter() - t0:.0f}s; now: python eval/summary.py {rel(log)} --label {args.label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
