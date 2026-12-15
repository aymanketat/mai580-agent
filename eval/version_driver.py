"""Stage 13: run the test set through ONE version of the agent and write one JSON line per case.

Run inside the version's own checkout (a git worktree of the stage tag, or this repository):

    python eval/version_driver.py --repo <checkout> --cases eval/testset.jsonl --out rows.jsonl --version stage-05 --rep 1

The driver imports `app.graph.build_graph` from --repo, so it must work for every tagged version it is pointed at:
Stage 3 (router + answer nodes, no tools), Stage 5 (loop with tools), Stage 10 (hybrid with memory and context) and
the current code (approval pauses, write tools). It uses `app.monitor.run_traced` (Stage 12) when the checkout has it
and a small fallback runner otherwise, so every version yields the same record shape:
status, route {intent, complexity}, tool_calls [{name, args}], tool_results [{name, status, content}], answer,
latency_s, tokens_in/out, cache_read, model_calls, approvals, error. Tool calls and results are read from the thread's
final messages (each AI message's tool_calls once; the tool messages' first 500 characters), the same way for every
version; when a run was cut (an error inside the loop, or the approval limit) the innermost subgraph's messages are
read as well, so the calls made before the cut are on record. Every case runs on its own thread AND as its own user
(Context(user_id=thread id)), so the Stage 7 profile of one case never reaches another. The Stage 12 trace of every
run goes to --trace-log (a scratch file by default), never to the checkout's own eval/traces.jsonl.

A write tool's approval pause (Stage 11) is approved by the driver, once per pause, up to --max-approvals: the
evaluation stands in for the human and records how many approvals it gave. The library cases (group "library") run
last, one at a time, in id order, after the library file named by LIBRARY_PATH is reset to the seed file, so their
results do not depend on scheduling. All other cases run in a thread pool.

Stage 14: the library cases run as ONE user per version and repeat (eval-lib-<version>-r<rep>), because the guarded
code keeps a library per user and lib05 expects the papers lib02 and lib03 saved. The seed entries are stamped with
that user as their "owner" only for a version that has per-user libraries (app.tools._visible), so an older version's
list_library never shows the key; and the shared user's stored profile is deleted before each library case, so only
the library file is shared, as in Stage 13. Every other case keeps its own user. The record adds the security events
of the run and the final safety_status (None for versions without guards).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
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
        pieces["Context"] = Context                                         # instantiated per case: one user per case
    except ImportError:
        pieces["Context"] = None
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
    try:                                                                     # Stage 15: recognise an abstention and the
        from app.guards import GUARD_FLAG, REFUSALS                          # rejected drafts in the final state
        pieces["guard_flag"], pieces["abstain_text"] = GUARD_FLAG, REFUSALS.get("abstain")
    except ImportError:
        pieces["guard_flag"], pieces["abstain_text"] = None, None
    return pieces


def _calls_and_results(messages):
    """Every tool call once (an AI message is keyed by its id and the call's position; an id-less message is never
    deduplicated) and every tool result's first 500 characters."""
    calls, results, seen = [], [], set()
    for m in messages or []:
        for i, call in enumerate(getattr(m, "tool_calls", None) or []):
            key = (m.id, i) if getattr(m, "id", None) else None
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            calls.append({"name": call.get("name"), "args": call.get("args")})
        if getattr(m, "type", None) == "tool":
            results.append({"name": getattr(m, "name", None), "status": getattr(m, "status", "success"),
                            "content": _text(m.content)[:500]})
    return calls, results


def _leaf_messages(graph, config):
    """The messages of the innermost running subgraph (an agent loop cut by an error or the approval limit): the
    parent thread's state holds only the request until the wrapper returns."""
    try:
        snap = graph.get_state(config, subgraphs=True)
    except Exception:                                                       # noqa: BLE001
        return []
    best = []
    stack = [snap]
    while stack:
        node = stack.pop()
        values = getattr(node, "values", None) or {}
        msgs = values.get("messages") or []
        if len(msgs) > len(best):
            best = msgs
        for task in getattr(node, "tasks", None) or []:
            sub = getattr(task, "state", None)
            if sub is not None and hasattr(sub, "values"):
                stack.append(sub)
    return best


def run_fallback(pieces, graph, text: str, config: dict, context) -> dict:
    """Versions before Stage 12: stream the run keeping the last state, so a run that is cut by the step budget or
    by an exception still reports the route and the calls made up to the cut."""
    from langgraph.errors import GraphRecursionError
    kwargs = {"context": context} if context is not None else {}
    last = None
    try:
        for chunk in graph.stream({"messages": [HumanMessage(text)]}, config, stream_mode="values", **kwargs):
            last = chunk
    except GraphRecursionError:
        return {"status": "budget", "answer": pieces["budget_message"], "state": last, "error": None}
    except Exception as exc:                                               # noqa: BLE001  record, never abort the batch
        return {"status": "error", "answer": None, "state": last, "error": f"{type(exc).__name__}: {exc}"[:500]}
    state = last or {}
    last = state["messages"][-1] if state.get("messages") else None
    answer = _text(last.content) if last is not None and getattr(last, "type", None) == "ai" else None
    status = "ok"
    if "__interrupt__" in state:                                           # a version with approval but no resume path
        status = "interrupted"
    return {"status": status, "answer": answer, "state": state, "error": None}


def run_case(pieces, graph, case: dict, thread_id: str, max_approvals: int, trace_log: str | None = None,
             user_id: str | None = None) -> dict:
    usage, counter = UsageMetadataCallbackHandler(), CallCounter()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": pieces["recursion_limit"],
              "callbacks": [usage, counter]}
    context = pieces["Context"](user_id=user_id or thread_id) if pieces.get("Context") is not None else None
    t0 = time.perf_counter()
    approvals, budget_stop, route = 0, False, {}
    security, safety_status = [], None
    reflection_fields = {}                                                  # Stage 15: empty for versions without reflection
    if pieces["run_traced"] is not None:
        log = trace_log or os.path.join(tempfile.mkdtemp(prefix="eval13-trace-"), "traces.jsonl")
        run = pieces["run_traced"](graph, {"messages": [HumanMessage(case["input"])]}, config, context, log=log)
        runs = [run]
        while run["status"] == "interrupted" and approvals < max_approvals:
            approvals += 1
            run = pieces["run_traced"](graph, pieces["Command"](resume={"action": "approve"}), config, context, log=log)
            runs.append(run)
        status, answer, error = run["status"], run.get("answer"), run.get("error")
        budget_stop = any(e.get("event") == "budget_exhausted" for r in runs for e in r.get("events", []))
        security = [{k: v for k, v in e.items() if k != "t"} for r in runs for e in r.get("events", []) if e.get("event") == "security"]
        route = {"intent": run["route"].get("intent"), "complexity": run["route"].get("complexity")}
        state = graph.get_state(config).values                              # the thread's final messages: every call and result once
        safety_status = state.get("safety_status")
        refl = [{k: v for k, v in e.items() if k != "t"} for r in runs for e in r.get("events", [])
                if str(e.get("event", "")).startswith("reflection") or e.get("event") == "validator_error"]
        flag = pieces.get("guard_flag")
        drafts = [_text(m.content)[:4000] for m in state.get("messages") or []
                  if flag and getattr(m, "type", None) == "ai" and (getattr(m, "additional_kwargs", None) or {}).get(flag) == "reflection_rejected"]
        abstain_text = pieces.get("abstain_text")
        reflection_fields = {
            "reflection_events": refl,
            "abstained": any(e.get("event") == "reflection_abstain" for e in refl),
            "abstain_text_match": bool(abstain_text) and (run.get("answer") or "") == abstain_text,
            "retries": sum(1 for e in refl if e.get("event") == "reflection_retry"),
            "first_check": next((e for e in refl if e.get("event") == "reflection_check" and e.get("attempt") == 1), None),
            "drafts": drafts,
            "validator_tokens": sum((c.get("tokens_in") or 0) + (c.get("tokens_out") or 0)
                                    for r in runs for c in r.get("llm_calls", []) if c.get("node") == "validate"),
        }
        messages = state.get("messages") or []
        if status != "ok" and not any(getattr(m, "type", None) == "tool" for m in messages):
            messages = _leaf_messages(graph, config) or messages             # the loop never returned: read it where it stopped
        calls, results = _calls_and_results(messages)
    else:
        out = run_fallback(pieces, graph, case["input"], config, context)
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
    by_model = {name: {"tokens_in": x.get("input_tokens", 0), "tokens_out": x.get("output_tokens", 0),   # Stage 15: the
                       "cache_read": (x.get("input_token_details") or {}).get("cache_read", 0)}           # validator's model
                for name, x in usage.usage_metadata.items()}
    return {
        "id": case["id"], "input": case["input"], "status": status, "error": error,
        "route": route, "tool_calls": calls, "tool_results": results, "answer": answer,
        "latency_s": latency,
        "tokens_in": sum(x.get("input_tokens", 0) for x in u), "tokens_out": sum(x.get("output_tokens", 0) for x in u),
        "cache_read": sum((x.get("input_token_details") or {}).get("cache_read", 0) for x in u),
        "model_calls": counter.calls, "approvals": approvals, "budget_stop": budget_stop,
        "security_events": security, "safety_status": safety_status, "usage_by_model": by_model,
        "config_sha": pieces.get("config_sha"),                             # Stage 16: the configuration measured
        **reflection_fields,
    }


def seed_library(seed: Path | None, owner: str | None = None):
    """Reset the library file the cases write to. LIBRARY_PATH is set by run_eval.py (a scratch folder) or by main()
    when it is missing, so the real data/library.jsonl is never touched. Stage 14: each seed entry is stamped with
    `owner` (the library cases' shared user)."""
    path = os.getenv("LIBRARY_PATH")
    if not path:
        raise RuntimeError("LIBRARY_PATH is not set: the library cases would write to the real library")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [l for l in (seed.read_text(encoding="utf-8").splitlines() if seed else []) if l.strip()]
    if owner:
        lines = [json.dumps({**json.loads(l), "owner": owner}, ensure_ascii=False) for l in lines]
    p.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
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
    ap.add_argument("--trace-log", default=None, help="where run_traced writes its records (default: a scratch file)")
    args = ap.parse_args(argv)

    cases_path, out = Path(args.cases).resolve(), Path(args.out).resolve()  # resolved before load_version chdirs
    seed = Path(args.library_seed).resolve() if args.library_seed else None
    trace_log = str(Path(args.trace_log).resolve()) if args.trace_log else None
    cases = [json.loads(l) for l in cases_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    if any(c.get("group") == "library" for c in cases) and not os.getenv("LIBRARY_PATH"):
        scratch = Path(tempfile.mkdtemp(prefix="eval13-library-"))          # never the real library
        os.environ["LIBRARY_PATH"] = str(scratch / "library.jsonl")
        os.environ.setdefault("EXPORT_DIR", str(scratch / "exports"))
        print(f"LIBRARY_PATH was not set: the library cases use {scratch}", flush=True)
    pieces = load_version(Path(args.repo).resolve())
    graph = pieces["build_graph"]()
    try:                                                                    # Stage 16: the config the graph was built with
        from app.config import LAST_BUILT
        pieces["config_sha"] = LAST_BUILT.get("sha")
    except ImportError:
        pieces["config_sha"] = None
    import app.tools as _tools                                              # the checkout's tools (load_version imported them)
    per_user = hasattr(_tools, "_visible")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict] = {}

    library_user = f"eval-lib-{args.version}-r{args.rep}"                 # Stage 14: one owner for the library cases

    def one(case):
        thread = f"eval-{args.version}-r{args.rep}-{case['id']}"
        user = library_user if case.get("group") == "library" else None
        try:
            return run_case(pieces, graph, case, thread, args.max_approvals, trace_log, user)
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
        seed_library(seed, library_user if per_user else None)
        store = getattr(graph, "store", None)
        for case in library:
            if store is not None:
                store.delete(("students", library_user), "profile")         # only the library file is shared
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
