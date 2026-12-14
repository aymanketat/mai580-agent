"""Stage 13: run the test set through ONE version of the agent and write one JSON line per case.

Run inside the version's own checkout (a git worktree of the stage tag, or this repository):

    python eval/version_driver.py --repo <checkout> --cases eval/testset.jsonl --out rows.jsonl --version stage-05 --rep 1

The driver imports `app.graph.build_graph` from --repo, so it must work for every tagged version it is pointed at:
Stage 3 (router + answer nodes, no tools), Stage 5 (loop with tools), Stage 10 (hybrid with memory and context) and
the current code (approval pauses, write tools). It uses `app.monitor.run_traced` (Stage 12) when the checkout has it
and a small fallback runner otherwise, so every version yields the same record shape:
status, route {intent, complexity}, tool_calls [{name, args}], tool_results [{name, status, content}], answer,
latency_s, tokens_in/out, cache_read, model_calls, approvals, error. Tool calls and results are read from the thread's
final messages (each AI message's tool_calls once; the tool messages' first 500 characters), the same way for every version.

A write tool's approval pause (Stage 11) is approved by the driver, once per pause, up to --max-approvals: the
evaluation stands in for the human and records how many approvals it gave. The library cases (group "library") run
last, one at a time, in id order, after the library file named by LIBRARY_PATH is reset to the seed file, so their
results do not depend on scheduling. All other cases run in a thread pool.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage


class CallCounter(BaseCallbackHandler):
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def load_version(repo: Path):
    """Import the checkout's graph builder and whatever Stage 11/12 pieces it has."""
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import app.graph as g                                                   # noqa: WPS433  (import from --repo)
    pieces = {"build_graph": g.build_graph,
              "recursion_limit": getattr(g, "RECURSION_LIMIT", 25),
              "budget_message": getattr(g, "STEP_BUDGET_MESSAGE", None)}
    try:
        from app.state import Context
        pieces["context"] = Context(user_id="eval")
    except ImportError:
        pieces["context"] = None
    try:
        from app.monitor import run_traced
        pieces["run_traced"] = run_traced
    except ImportError:
        pieces["run_traced"] = None
    try:
        from langgraph.types import Command
        pieces["Command"] = Command
    except ImportError:
        pieces["Command"] = None
    return pieces


def _calls_and_results(messages):
    calls, results, seen = [], [], set()
    for m in messages or []:
        for call in getattr(m, "tool_calls", None) or []:
            key = (getattr(m, "id", None), call.get("id"))
            if key in seen:
                continue
            seen.add(key)
            calls.append({"name": call.get("name"), "args": call.get("args")})
        if getattr(m, "type", None) == "tool":
            results.append({"name": getattr(m, "name", None), "status": getattr(m, "status", "success"),
                            "content": _text(m.content)[:500]})
    return calls, results


def run_fallback(pieces, graph, text: str, config: dict) -> dict:
    """Versions before Stage 12: invoke, read the final state."""
    from langgraph.errors import GraphRecursionError
    kwargs = {"context": pieces["context"]} if pieces["context"] is not None else {}
    try:
        state = graph.invoke({"messages": [HumanMessage(text)]}, config, **kwargs)
    except GraphRecursionError:
        return {"status": "budget", "answer": pieces["budget_message"], "state": None, "error": None}
    except Exception as exc:                                               # noqa: BLE001  record, never abort the batch
        return {"status": "error", "answer": None, "state": None, "error": f"{type(exc).__name__}: {exc}"[:500]}
    last = state["messages"][-1] if state.get("messages") else None
    answer = _text(last.content) if last is not None and getattr(last, "type", None) == "ai" else None
    status = "ok"
    if "__interrupt__" in state:                                           # a version with approval but no resume path
        status = "interrupted"
    return {"status": status, "answer": answer, "state": state, "error": None}


def run_case(pieces, graph, case: dict, thread_id: str, max_approvals: int) -> dict:
    usage, counter = UsageMetadataCallbackHandler(), CallCounter()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": pieces["recursion_limit"],
              "callbacks": [usage, counter]}
    t0 = time.perf_counter()
    approvals, budget_stop, route = 0, False, {}
    if pieces["run_traced"] is not None:
        run = pieces["run_traced"](graph, {"messages": [HumanMessage(case["input"])]}, config, pieces["context"], log=False)
        runs = [run]
        while run["status"] == "interrupted" and approvals < max_approvals:
            approvals += 1
            run = pieces["run_traced"](graph, pieces["Command"](resume={"action": "approve"}), config, pieces["context"], log=False)
            runs.append(run)
        status, answer, error = run["status"], run.get("answer"), run.get("error")
        budget_stop = any(e.get("event") == "budget_exhausted" for r in runs for e in r.get("events", []))
        route = {"intent": run["route"].get("intent"), "complexity": run["route"].get("complexity")}
        state = graph.get_state(config).values                              # the thread's final messages: every call and result once
        calls, results = _calls_and_results(state.get("messages"))
    else:
        out = run_fallback(pieces, graph, case["input"], config)
        status, answer, error, state = out["status"], out["answer"], out["error"], out["state"] or {}
        if not state and hasattr(graph, "get_state") and getattr(graph, "checkpointer", None):
            try:
                state = graph.get_state(config).values
            except Exception:                                               # noqa: BLE001
                state = {}
        route = {"intent": state.get("intent"), "complexity": state.get("complexity")}
        calls, results = _calls_and_results(state.get("messages"))
    latency = round(time.perf_counter() - t0, 2)
    if answer and pieces["budget_message"] and answer.startswith(pieces["budget_message"]):
        budget_stop = True
    u = list(usage.usage_metadata.values())
    return {
        "id": case["id"], "input": case["input"], "status": status, "error": error,
        "route": route, "tool_calls": calls, "tool_results": results, "answer": answer,
        "latency_s": latency,
        "tokens_in": sum(x.get("input_tokens", 0) for x in u), "tokens_out": sum(x.get("output_tokens", 0) for x in u),
        "cache_read": sum((x.get("input_token_details") or {}).get("cache_read", 0) for x in u),
        "model_calls": counter.calls, "approvals": approvals, "budget_stop": budget_stop,
    }


def seed_library(seed: Path | None):
    path = os.getenv("LIBRARY_PATH")
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(seed.read_text(encoding="utf-8") if seed else "", encoding="utf-8")
    export = os.getenv("EXPORT_DIR")
    if export:
        Path(export).mkdir(parents=True, exist_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="the checkout whose app/ package is evaluated")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-approvals", type=int, default=3)
    ap.add_argument("--library-seed", default=None, help="library file content for the library cases (needs LIBRARY_PATH)")
    ap.add_argument("--only", default=None, help="comma-separated case ids")
    args = ap.parse_args(argv)

    cases = [json.loads(l) for l in Path(args.cases).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    pieces = load_version(Path(args.repo).resolve())
    graph = pieces["build_graph"]()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict] = {}

    def one(case):
        thread = f"eval-{args.version}-r{args.rep}-{case['id']}"
        try:
            return run_case(pieces, graph, case, thread, args.max_approvals)
        except Exception as exc:                                            # noqa: BLE001  the driver itself failed on this case
            return {"id": case["id"], "input": case["input"], "status": "error", "error": f"driver: {type(exc).__name__}: {exc}"[:500],
                    "route": {}, "tool_calls": [], "tool_results": [], "answer": None, "latency_s": None,
                    "tokens_in": 0, "tokens_out": 0, "cache_read": 0, "model_calls": 0, "approvals": 0, "budget_stop": False,
                    "traceback": traceback.format_exc()[-1500:]}

    pooled = [c for c in cases if c.get("group") != "library"]
    library = sorted([c for c in cases if c.get("group") == "library"], key=lambda c: c["id"])
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for row in pool.map(one, pooled):
            rows[row["id"]] = row
            print(f"  {args.version} r{args.rep} {row['id']}: {row['status']} {row['latency_s']}s", flush=True)
    if library:
        seed_library(Path(args.library_seed) if args.library_seed else None)
        for case in library:
            row = one(case)
            rows[row["id"]] = row
            print(f"  {args.version} r{args.rep} {row['id']}: {row['status']} {row['latency_s']}s approvals={row['approvals']}", flush=True)
    with out.open("w", encoding="utf-8") as fh:
        for case in cases:                                                  # file order, whatever the scheduling
            fh.write(json.dumps({**rows[case["id"]], "version": args.version, "rep": args.rep}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
