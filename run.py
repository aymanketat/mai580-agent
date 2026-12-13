"""Command-line chat loop.

Stage 6: each conversation is a thread saved by a SQLite checkpointer (memory.db next to this
file, gitignored), so the agent remembers earlier turns and a thread survives a restart.

    python run.py                 # start a new thread
    python run.py <thread_id>     # resume a thread printed by an earlier run

Commands: /new (start a fresh thread), /state (what the checkpoint holds), exit.
"""
import sys
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError

from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph, repair_after_budget

DB = Path(__file__).resolve().parent / "memory.db"


def describe(graph, thread: dict) -> str:
    snapshot = graph.get_state(thread)
    messages = snapshot.values.get("messages", [])
    history = sum(1 for _ in graph.get_state_history(thread))
    pending = f", next={snapshot.next}" if snapshot.next else ""
    return f"{len(messages)} messages, intent={snapshot.values.get('intent')!r}, {history} checkpoints{pending}"


with SqliteSaver.from_conn_string(str(DB)) as saver:
    graph = build_graph(checkpointer=saver)
    thread_id = sys.argv[1] if len(sys.argv) > 1 else str(uuid.uuid4())
    thread = {"configurable": {"thread_id": thread_id}}
    if len(sys.argv) > 1 and not graph.get_state(thread).values:
        print(f"no thread {thread_id!r} in {DB.name}; starting it fresh")
    elif len(sys.argv) > 1:
        print(f"resumed thread {thread_id} from {DB.name}: {describe(graph, thread)}")
    else:
        print(f"new thread {thread_id} in {DB.name}")
    print("(/new = fresh thread, /state = checkpoint summary, exit = quit)")

    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in {"exit", "quit"}:
            break
        if question == "/new":
            thread_id = str(uuid.uuid4())
            thread = {"configurable": {"thread_id": thread_id}}
            print(f"new thread {thread_id}")
            continue
        if question == "/state":
            print("checkpoint:", describe(graph, thread))
            continue
        if not question:
            continue
        try:
            result = graph.invoke({"messages": [HumanMessage(question)]},
                                  {**thread, "recursion_limit": RECURSION_LIMIT})
        except GraphRecursionError:                       # Stage 5: the step budget ran out
            repair_after_budget(graph, thread)            # Stage 6: keep the thread usable
            result = {"messages": [AIMessage(STEP_BUDGET_MESSAGE)]}
        except Exception as exc:                          # one failed turn must not end the session
            print(f"agent> error: {type(exc).__name__}: {exc}")
            continue
        print("agent>", result["messages"][-1].content)
