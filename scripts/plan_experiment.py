"""Stage 9 experiment: the plain agent loop (Stage 5) against plan-then-execute (Stage 9).

    python scripts/plan_experiment.py run eval/stage09_long_requests.jsonl eval/results/stage09_long.jsonl
    python scripts/plan_experiment.py run eval/stage05_multistep.jsonl eval/results/stage09_short.jsonl
    python scripts/plan_experiment.py trace "a long request"      # full graph, one run -> notes/stage09_plan_trace.md

Both variants run without router or memory, on the same requests, one run each:
  loop     = the Stage 5 agent <-> tools graph with five tool rounds (the Stage 5 experiment's budget; the
             deployed agent branch got four under RECURSION_LIMIT = 14 because of the memory nodes in
             Stages 7-9; since Stage 10 it gets the same five under AGENT_LIMIT = 12 inside its node)
  planner  = planner -> executor -> replanner, each executor run being the same loop with three rounds
Per run: answer, tool calls (with the step that made them), model calls, tokens, latency, the plan
and its revisions, and whether a budget stopped the run. Rows are appended as they finish.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler   # noqa: E402
from langchain_core.messages import HumanMessage                                           # noqa: E402
from langgraph.errors import GraphRecursionError                                           # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph                    # noqa: E402
from app.planning import PLANNER_LIMIT, build_planner_graph, build_react_graph             # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOOP_LIMIT = 12          # __start__ + agent + 5 x (tools, agent) = 11 node executions fit under 12: five tool rounds, as in Stage 5


class CallCounter(BaseCallbackHandler):
    """Counts model calls, so a token total can be read as calls x size."""
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1


def stream_run(graph, text: str, recursion_limit: int) -> dict:
    usage, counter = UsageMetadataCallbackHandler(), CallCounter()
    nodes, tool_calls, plans, steps, final, error = [], [], [], [], None, None
    approvals = 0                                         # Stage 11: approval requests seen (nobody decides here)
    t0 = time.perf_counter()
    try:
        for namespace, update in graph.stream({"messages": [HumanMessage(text)]}, stream_mode="updates", subgraphs=True,
                                              config={"callbacks": [usage, counter], "recursion_limit": recursion_limit}):
            node, payload = next(iter(update.items()))
            if node == "__interrupt__":                   # Stage 11: an approval request, not a node update
                approvals += not namespace                # (emitted once per namespace level; count the top one)
                continue
            path = "/".join([ns.split(":")[0] for ns in namespace] + [node])
            nodes.append(path)
            payload = payload or {}
            for m in payload.get("messages", []):
                for call in getattr(m, "tool_calls", None) or []:
                    tool_calls.append({"name": call["name"], "args": call["args"], "step": len(steps) + 1 if plans else None})
                if not namespace and m.type == "ai" and m.content:
                    final = m.content
            if "plan" in payload and node in ("planner", "replanner"):
                plans.append(list(payload["plan"]))
            if "past_steps" in payload and node == "executor":
                steps.extend([list(s) for s in payload["past_steps"]])
    except GraphRecursionError:
        final, error = STEP_BUDGET_MESSAGE, "budget"
    except Exception as exc:                              # one failed run must not stop the set
        error = f"{type(exc).__name__}: {exc}"
    u = usage.usage_metadata.values()
    return {"answer": final, "error": error, "approvals": approvals, "nodes": nodes, "tool_calls": tool_calls, "n_tool_calls": len(tool_calls),
            "model_calls": counter.calls, "input_tokens": sum(x["input_tokens"] for x in u),
            "output_tokens": sum(x["output_tokens"] for x in u), "latency_s": round(time.perf_counter() - t0, 2),
            "plans": plans, "steps": steps}


def run(src: Path, dst: Path):
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    variants = {"loop": (build_react_graph(), LOOP_LIMIT), "planner": (build_planner_graph(), PLANNER_LIMIT)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("", encoding="utf-8")
    for q in rows:
        for name, (graph, limit) in variants.items():
            r = stream_run(graph, q["text"], limit)
            row = {**q, "variant": name, **r}
            with dst.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{name:7s}] {q['text'][:60]}… tools={r['n_tool_calls']} calls={r['model_calls']} in={r['input_tokens']} "
                  f"{r['latency_s']}s steps={len(r['steps'])} error={r['error']}\n          -> {(r['answer'] or '')[:140]}")


def trace(text: str):
    """One run of the full graph, every update written to notes/stage09_plan_trace.md."""
    graph = build_graph(checkpointer=False)
    lines = [f"# Stage 9 plan trace\n\nRequest: {text}\n", "Streamed with `stream_mode=\"updates\", subgraphs=True`; nested graphs are indented.\n"]
    try:
        for namespace, update in graph.stream({"messages": [HumanMessage(text)]}, stream_mode="updates", subgraphs=True,
                                              config={"recursion_limit": RECURSION_LIMIT}):
            node, payload = next(iter(update.items()))
            if node == "__interrupt__":                   # Stage 11: an approval request, not a node update
                if not namespace:
                    lines.append("\n**APPROVAL REQUESTED** (the trace runs without a checkpointer: nobody decides, the run ends here)\n")
                continue
            depth = len(namespace)
            path = "/".join([ns.split(":")[0] for ns in namespace] + [node])
            lines.append(f"\n{'#' * (depth + 2)} {path}\n")
            for key, value in (payload or {}).items():
                if key == "messages":
                    for m in value:
                        calls = [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in (getattr(m, "tool_calls", None) or [])]
                        body = str(m.content).replace("\n", " ")
                        lines.append(f"- **{m.type}**: {body[:700]}" + (f"\n  - tool_calls: {'; '.join(calls)}" if calls else ""))
                elif key == "plan":
                    lines.append("- **plan**: " + ("(empty — done)" if not value else "\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(value, 1))))
                elif key == "past_steps":
                    for step, result in value:
                        lines.append(f"- **step done**: {step}\n  - result: {str(result).replace(chr(10), ' ')[:700]}")
                else:
                    lines.append(f"- **{key}**: {str(value)[:300]}")
    except GraphRecursionError:
        lines.append(f"\n**step budget reached** — {STEP_BUDGET_MESSAGE}")
    out = ROOT / "notes" / "stage09_plan_trace.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(lines)} lines)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "trace":
        trace(" ".join(sys.argv[2:]))
