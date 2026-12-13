"""Stage 6: show that a SqliteSaver thread survives a process restart.

Run it twice, in two separate processes, with the same database and thread id:

    python scripts/sqlite_restart_demo.py demo.db sara "My name is Sara and I study transformers."
    python scripts/sqlite_restart_demo.py demo.db sara "What is my name and what do I study?"

The second process starts with the thread's messages already on disk and answers from them.
A different thread id on the same database knows nothing. (*.db files are gitignored.)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.messages import AIMessage, HumanMessage   # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver       # noqa: E402
from langgraph.errors import GraphRecursionError          # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph, repair_after_budget   # noqa: E402

db, thread_id, question = sys.argv[1], sys.argv[2], " ".join(sys.argv[3:])
with SqliteSaver.from_conn_string(db) as saver:
    graph = build_graph(checkpointer=saver)
    cfg = {"configurable": {"thread_id": thread_id}}
    before = len(graph.get_state(cfg).values.get("messages", []))
    try:
        out = graph.invoke({"messages": [HumanMessage(question)]}, {**cfg, "recursion_limit": RECURSION_LIMIT})
    except GraphRecursionError:
        repair_after_budget(graph, cfg)
        out = {"messages": [AIMessage(STEP_BUDGET_MESSAGE)]}
    history = sum(1 for _ in graph.get_state_history(cfg))
    print(f"process {os.getpid()}: thread {thread_id!r} had {before} messages on disk before this call, "
          f"{len(out['messages'])} after; {history} checkpoints in its history")
    print("agent>", out["messages"][-1].content)
