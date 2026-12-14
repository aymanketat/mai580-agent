"""Print the graph as Mermaid and stream one run node by node.

    python scripts/inspect_graph.py                    # diagram only
    python scripts/inspect_graph.py "your question"    # diagram + streamed run

The streamed run uses the same budgets and fallback message as run.py. Since Stage 10 the agent loop
runs inside its node with its own budget (AGENT_LIMIT): when it runs out, the node returns the
fallback message with what the tools had found and the run continues to `remember`; the main graph's
own limit is RECURSION_LIMIT, which only a stopped parent graph reaches. Both cases are reported as
budget_exceeded.
"""
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # author names are not cp1252

from langchain_core.messages import HumanMessage          # noqa: E402
from langgraph.errors import GraphRecursionError          # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph   # noqa: E402


def stream_run(graph, question: str, recursion_limit: int = RECURSION_LIMIT, out=print) -> dict:
    """Stream one run, printing each node's update. Returns what happened, for tests and scripts."""
    steps, nested, final, budget_exceeded = 0, 0, None, False   # steps = main-graph node updates (the budget's unit)
    t0 = time.perf_counter()
    try:
        # Stage 9: subgraphs=True also shows the planner loop and each executor's agent loop,
        # which run inside the plan_execute node; nested updates are indented by depth.
        for namespace, update in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates", subgraphs=True,
                                              config={"recursion_limit": recursion_limit,
                                                      "configurable": {"thread_id": uuid.uuid4().hex}}):   # Stage 6: one thread per run
            if namespace:
                nested += 1
            else:
                steps += 1
            node, payload = next(iter(update.items()))
            indent = "    " * len(namespace)
            path = "/".join([ns.split(":")[0] for ns in namespace] + [node])
            out(f"\n{indent}--- {path} ---")
            for key, value in (payload or {}).items():
                if key == "messages":
                    for m in value:
                        usage = getattr(m, "usage_metadata", None)
                        calls = [c["name"] for c in (getattr(m, "tool_calls", None) or [])]
                        out(f"{indent}[{m.type}] {str(m.content)[:600]}" + (f"  tool_calls={calls}" if calls else ""))
                        if usage:
                            out(f"{indent}    tokens: {usage}")
                        if not namespace and m.type == "ai" and m.content:   # the main graph's answer
                            final = m.content
                else:
                    out(f"{indent}{key}: {str(value)[:600]}")
    except GraphRecursionError:                           # Stage 5: the step budget ran out
        budget_exceeded, final = True, STEP_BUDGET_MESSAGE
        out(f"\n--- step budget of {recursion_limit} reached ---\n{STEP_BUDGET_MESSAGE}")
    if not budget_exceeded and final and str(final).startswith(STEP_BUDGET_MESSAGE):   # Stage 10: the agent's budget ran out inside its node (the parent graph finished)
        budget_exceeded = True
        out("\n--- the agent's step budget was reached inside its node (AGENT_LIMIT) ---")
    out(f"\nlatency: {time.perf_counter() - t0:.2f}s, steps: {steps}" + (f" (+{nested} nested updates)" if nested else ""))
    return {"steps": steps, "nested": nested, "budget_exceeded": budget_exceeded, "answer": final}


if __name__ == "__main__":
    graph = build_graph()
    print(graph.get_graph().draw_mermaid())
    if len(sys.argv) > 1:
        stream_run(graph, " ".join(sys.argv[1:]))
