"""Command-line chat loop.

Stage 6: each conversation is a thread saved by a SQLite checkpointer (memory.db next to this
file, gitignored), so the agent remembers earlier turns and a thread survives a restart.
Stage 7: the agent also keeps a profile per user in a SQLite store (profiles.db), across threads.
The user id is asked at start-up and passed as runtime context; the model never chooses it. A
thread belongs to the user who started it and is not resumed as someone else. An empty id runs
anonymously: no profile is read or written.

    python run.py                 # start a new thread
    python run.py <thread_id>     # resume a thread printed by an earlier run

Commands: /new (fresh thread, same user), /state (what the checkpoint holds),
/profile (what the store knows about you), /forget (delete your profile and start a fresh
thread, so the old conversation cannot re-create it), exit.
"""
import re
import sys
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.store.sqlite import SqliteStore

from app.graph import RECURSION_LIMIT, build_graph, repair_after_budget
from app.nodes import PROFILE_NAMESPACE
from app.state import Context

HERE = Path(__file__).resolve().parent
DB, PROFILES = HERE / "memory.db", HERE / "profiles.db"


def describe(graph, thread: dict) -> str:
    snapshot = graph.get_state(thread)
    messages = snapshot.values.get("messages", [])
    history = sum(1 for _ in graph.get_state_history(thread))
    pending = f", next={snapshot.next}" if snapshot.next else ""
    return f"{len(messages)} messages, intent={snapshot.values.get('intent')!r}, complexity={snapshot.values.get('complexity')!r}, {history} checkpoints{pending}"


def ask_user_id() -> str | None:
    """A store namespace label may not contain '.', so an id like an e-mail is normalised."""
    try:
        raw = input("user id (Enter = anonymous, no profile)> ").strip()
    except (EOFError, KeyboardInterrupt):
        sys.exit(0)
    if not raw:
        return None
    user_id = re.sub(r"[^A-Za-z0-9_@+-]", "_", raw)
    if user_id != raw:
        print(f"user id stored as {user_id!r}")
    return user_id


def new_thread() -> tuple[str, dict]:
    tid = str(uuid.uuid4())
    return tid, {"configurable": {"thread_id": tid}}


with SqliteSaver.from_conn_string(str(DB)) as saver, SqliteStore.from_conn_string(str(PROFILES)) as store:
    store.setup()
    graph = build_graph(checkpointer=saver, store=store)
    user_id = ask_user_id()
    context = Context(user_id=user_id) if user_id else None
    namespace = (PROFILE_NAMESPACE, user_id) if user_id else None

    if len(sys.argv) > 1:
        thread_id = sys.argv[1]
        thread = {"configurable": {"thread_id": thread_id}}
        owner = graph.get_state(thread).values.get("user_id")
        if not graph.get_state(thread).values:
            print(f"no thread {thread_id!r} in {DB.name}; starting it fresh")
        elif owner and owner != user_id:
            print(f"thread {thread_id} belongs to another user; starting a new thread instead")
            thread_id, thread = new_thread()
        else:
            print(f"resumed thread {thread_id} from {DB.name}: {describe(graph, thread)}")
    else:
        thread_id, thread = new_thread()
        print(f"new thread {thread_id} in {DB.name}")
    if namespace:
        known = store.get(namespace, "profile")
        print(f"user {user_id}: profile {known.value if known else 'empty'}")
    else:
        print("anonymous: no profile is read or written this session")
    print("(/new = fresh thread, /state = checkpoint, /profile, /forget, exit)")

    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question in {"exit", "quit"}:
            break
        if question == "/new":
            thread_id, thread = new_thread()
            print(f"new thread {thread_id}")
            continue
        if question == "/state":
            print("checkpoint:", describe(graph, thread))
            continue
        if question in {"/profile", "/forget"} and not namespace:
            print("anonymous session: there is no profile")
            continue
        if question == "/profile":
            item = store.get(namespace, "profile")
            print("profile:", item.value if item else "empty")
            continue
        if question == "/forget":                         # Stage 14 relies on this
            store.delete(namespace, "profile")
            thread_id, thread = new_thread()              # the old thread could re-create the profile
            print(f"profile of {user_id} deleted; new thread {thread_id}")
            continue
        if not question:
            continue
        try:
            result = graph.invoke({"messages": [HumanMessage(question)]},
                                  {**thread, "recursion_limit": RECURSION_LIMIT}, context=context)
            reply = result["messages"][-1]
        except GraphRecursionError:                       # Stage 5: the step budget ran out
            reply = repair_after_budget(graph, thread)    # Stage 6: keep the thread usable
        except Exception as exc:                          # one failed turn must not end the session
            print(f"agent> error: {type(exc).__name__}: {exc}")
            continue
        print("agent>", reply.content)
