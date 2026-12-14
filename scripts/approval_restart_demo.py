"""Stage 11: a pending approval survives a process restart (SqliteSaver).

Run the phases in SEPARATE processes with the same database and thread id:

    python scripts/approval_restart_demo.py demo.db t1 ask "Save the LoRA paper to my library."
    python scripts/approval_restart_demo.py demo.db t1 status            # what the checkpoint holds
    python scripts/approval_restart_demo.py demo.db t1 approve           # a new process resumes the thread
    python scripts/approval_restart_demo.py demo.db t1 reject "not now"

`ask` sends the request and exits while the approval is pending (the pause is saved by the
checkpointer). `approve` / `reject` open the database in a new process, find the pending request
with pending_approval(), resume with Command(resume=...) and print what the tools did and what the
library holds. Set LIBRARY_PATH to keep the demo away from your real library (*.db and the library
file are gitignored).
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.messages import HumanMessage           # noqa: E402
from langgraph.checkpoint.sqlite import SqliteSaver        # noqa: E402
from langgraph.types import Command                        # noqa: E402

from app import tools                                      # noqa: E402
from app.graph import RECURSION_LIMIT, build_graph, pending_approval   # noqa: E402

db, thread_id, phase = sys.argv[1], sys.argv[2], sys.argv[3]
rest = " ".join(sys.argv[4:])
cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def library() -> list[str]:
    return [e["arxiv_id"] for e in tools._library_read()]


def checkpoint_rows() -> list[tuple]:
    con = sqlite3.connect(db)
    try:
        return con.execute("select checkpoint_ns, count(*) from checkpoints where thread_id=? group by checkpoint_ns",
                           (thread_id,)).fetchall()
    finally:
        con.close()


with SqliteSaver.from_conn_string(db) as saver:
    graph = build_graph(checkpointer=saver)
    print(f"process {os.getpid()}: database {db}, thread {thread_id!r}, library {tools.LIBRARY_PATH.name}: {library()}")
    if phase == "ask":
        out = graph.invoke({"messages": [HumanMessage(rest)]}, cfg)
        if "__interrupt__" in out:
            request = out["__interrupt__"][0].value
            print("paused; APPROVAL NEEDED:")
            for line in request["actions"]:
                print("  -", line)
            print("exiting with the approval pending; library:", library())
        else:
            print("no approval was requested; agent>", out["messages"][-1].content)
    elif phase == "status":
        request = pending_approval(graph, cfg)
        snapshot = graph.get_state(cfg)
        print("pending approval:", json.dumps(request, ensure_ascii=False) if request else None)
        print("next:", snapshot.next, "| messages:", len(snapshot.values.get("messages", [])))
    elif phase in {"approve", "reject"}:
        request = pending_approval(graph, cfg)
        if not request:
            sys.exit("nothing is pending on this thread (a resume without a pending request would start a new run)")
        print("found the pending request:", request["actions"])
        decision = {"action": "approve"} if phase == "approve" else {"action": "reject", "reason": rest or "no reason given"}
        out = graph.invoke(Command(resume=decision), cfg)
        while "__interrupt__" in out:                      # a further write round in the same turn
            print("another approval was requested:", out["__interrupt__"][0].value["actions"], "-> same decision")
            out = graph.invoke(Command(resume=decision), cfg)
        for m in out["messages"]:
            if m.type == "tool":
                print(f"  tool {m.name}: {str(m.content)[:200]}")
        print("agent>", out["messages"][-1].content)
        print("library after:", library())
    else:
        sys.exit(__doc__)
    print("checkpoint rows by namespace:", checkpoint_rows())
