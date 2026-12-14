"""Run a question set through the current graph, one fresh run per question.

    python scripts/run_questions.py eval/stage01_questions.jsonl eval/results/stage01.jsonl

Input: one JSON object per line with at least {"text": ...}; other keys (label, rationale)
are copied through. Output: one line per question with the answer, latency, token usage,
the node sequence, and the tool calls made. Used by the experiments in every stage.
"""
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # author names are not cp1252

from langchain_core.callbacks import UsageMetadataCallbackHandler   # noqa: E402
from langchain_core.messages import HumanMessage          # noqa: E402
from langgraph.errors import GraphRecursionError          # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph   # noqa: E402


def run_one(graph, text: str, recursion_limit: int = RECURSION_LIMIT) -> dict:
    nodes, tool_calls, plans, steps, tool_results = [], [], [], [], []
    approvals = 0                                         # Stage 11: approval requests seen (unanswerable here)
    seen_calls, seen_results = set(), set()
    # Tokens are counted per LLM call, not per message: nodes that store .content in a
    # state field (Stage 2) or build a fresh AIMessage carry no usage_metadata.
    usage_cb = UsageMetadataCallbackHandler()
    t0 = time.perf_counter()
    final, budget_exceeded = None, False
    try:
        # Stage 9: subgraphs=True also yields the updates of graphs invoked inside a node (the
        # planner loop and, inside it, each executor's agent loop) as (namespace, update) pairs;
        # the namespace is () for the main graph and ("node:task_id", ...) for nested runs.
        for namespace, update in graph.stream({"messages": [HumanMessage(text)]}, stream_mode="updates", subgraphs=True,
                                              config={"callbacks": [usage_cb], "recursion_limit": recursion_limit,
                                                      "configurable": {"thread_id": uuid.uuid4().hex}}):   # Stage 6: a fresh thread per question
            node, payload = next(iter(update.items()))
            if node == "__interrupt__":                   # Stage 11: an approval request, not a node update. The run
                approvals += not namespace                # is not resumed here (no human decides), so it ends unanswered;
                continue                                  # the chunk arrives twice (loop namespace, then top level)
            nodes.append("/".join([ns.split(":")[0] for ns in namespace] + [node]))
            payload = payload or {}
            for m in payload.get("messages", []):
                # Stage 10: a compiled loop run inside a node is streamed twice, once per inner step
                # (namespace "agent/...") and once as the node's own update; the call id dedupes.
                for call in getattr(m, "tool_calls", []) or []:
                    if call.get("id") in seen_calls:
                        continue
                    seen_calls.add(call.get("id"))
                    tool_calls.append({"name": call["name"], "args": call["args"], "node": nodes[-1]})
                if m.type == "tool" and getattr(m, "tool_call_id", None) not in seen_results:
                    seen_results.add(m.tool_call_id)                     # what the tool returned: audit trail for grading
                    content = m.content if isinstance(m.content, str) else str(m.content)
                    tool_results.append({"name": m.name, "status": getattr(m, "status", "success"), "content": content[:500]})
                if not namespace and m.type == "ai" and m.content:   # the main graph's answer, not an inner step's
                    final = m.content
            if "plan" in payload and node in ("planner", "replanner"):
                plans.append(list(payload["plan"]))
            if "past_steps" in payload and node == "executor":
                steps.extend([list(s) for s in payload["past_steps"]])
    except GraphRecursionError:                           # Stage 5: the step budget ran out
        final, budget_exceeded = STEP_BUDGET_MESSAGE, True
    if final and str(final).startswith(STEP_BUDGET_MESSAGE):   # Stage 10: the agent's budget ran out inside its node
        budget_exceeded = True
    usage = usage_cb.usage_metadata.values()           # one entry per model name
    return {
        "answer": final,
        "latency_s": round(time.perf_counter() - t0, 2),
        "tokens": {"input": sum(u["input_tokens"] for u in usage),
                   "output": sum(u["output_tokens"] for u in usage)},
        "nodes": nodes,
        "approvals": approvals,
        "tool_calls": tool_calls,
        "tool_results": tool_results,   # Stage 10: first 500 chars of each tool result (Stage 5 Q5 could not be audited without them)
        "plans": plans,              # Stage 9: the planner's plan, then each replanner revision
        "steps": steps,              # Stage 9: (step, result) per executor run
        "budget_exceeded": budget_exceeded,
    }


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.parent.mkdir(parents=True, exist_ok=True)
    graph = build_graph()
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    with dst.open("w", encoding="utf-8") as out:
        for i, row in enumerate(rows, 1):
            result = {**row, **run_one(graph, row["text"])}
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(rows)}] {row['text']}")
            print(f"    nodes={result['nodes']} tools={[c['name'] for c in result['tool_calls']]} approvals={result['approvals']} "
                  f"latency={result['latency_s']}s tokens={result['tokens']}")
            print(f"    -> {(result['answer'] or '')[:300]}\n")
    print(f"wrote {len(rows)} results to {dst}")
