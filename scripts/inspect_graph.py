"""Print the graph as Mermaid and stream one run node by node.

    python scripts/inspect_graph.py                    # diagram only
    python scripts/inspect_graph.py "your question"    # diagram + streamed run
    python scripts/inspect_graph.py --approve "Save the LoRA paper to my library."   # Stage 11: approve write actions

The streamed run uses the same budgets and fallback message as run.py. Stage 11: when the agent wants
to run a write tool the stream stops at the approval request; the request is printed and REJECTED
(reason: inspection run) unless --approve is given, so inspecting a request never changes the library
by accident. The human decision itself belongs to run.py. Since Stage 10 the agent loop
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
from langgraph.types import Command                       # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_agent_graph, build_graph, pending_approval   # noqa: E402

INSPECTION_REJECT = {"action": "reject", "reason": "inspection run: write actions are not executed here"}


def stream_run(graph, question: str, recursion_limit: int = RECURSION_LIMIT, out=print, decide=None) -> dict:
    """Stream one run, printing each node's update. Returns what happened, for tests and scripts.
    Stage 11: `decide(request) -> dict` answers an approval request; the default rejects."""
    steps, nested, final, budget_exceeded = 0, 0, None, False   # steps = main-graph node updates (the budget's unit)
    approvals, decisions = [], []
    config = {"recursion_limit": recursion_limit, "configurable": {"thread_id": uuid.uuid4().hex}}   # Stage 6: one thread per run
    inputs = {"messages": [HumanMessage(question)]}
    t0 = time.perf_counter()
    try:
      while True:
        # Stage 9: subgraphs=True also shows the planner loop and each executor's agent loop,
        # which run inside the plan_execute node; nested updates are indented by depth.
        for namespace, update in graph.stream(inputs, stream_mode="updates", subgraphs=True, config=config):
            node, payload = next(iter(update.items()))
            if node == "__interrupt__":                   # Stage 11: the approval request
                continue
            if namespace:
                nested += 1
            else:
                steps += 1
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
        request = pending_approval(graph, config)
        if not request:
            break
        decision = (decide or (lambda r: INSPECTION_REJECT))(request)
        approvals.append(request)
        decisions.append(decision)
        out("\n--- APPROVAL NEEDED ---")
        for line in request.get("actions") or []:
            out(f"  - {line}")
        out(f"decision: {decision}")
        inputs = Command(resume=decision)                 # the same thread resumes from the pause
    except GraphRecursionError:                           # Stage 5: the step budget ran out
        budget_exceeded, final = True, STEP_BUDGET_MESSAGE
        out(f"\n--- step budget of {recursion_limit} reached ---\n{STEP_BUDGET_MESSAGE}")
    if not budget_exceeded and final and str(final).startswith(STEP_BUDGET_MESSAGE):   # Stage 10: the agent's budget ran out inside its node (the parent graph finished)
        budget_exceeded = True
        out("\n--- the agent's step budget was reached inside its node (AGENT_LIMIT) ---")
    out(f"\nlatency: {time.perf_counter() - t0:.2f}s, steps: {steps}" + (f" (+{nested} nested updates)" if nested else "")
        + (f", approvals: {len(approvals)}" if approvals else ""))
    return {"steps": steps, "nested": nested, "budget_exceeded": budget_exceeded, "answer": final,
            "approvals": approvals, "decisions": decisions}


if __name__ == "__main__":
    graph = build_graph()
    print(graph.get_graph().draw_mermaid())
    print("--- the agent loop (runs inside the agent node) ---")
    print(build_agent_graph().get_graph().draw_mermaid())
    args = [a for a in sys.argv[1:] if a != "--approve"]
    if args:
        decide = (lambda r: {"action": "approve"}) if "--approve" in sys.argv else None
        stream_run(graph, " ".join(args), decide=decide)
