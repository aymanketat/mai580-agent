"""Command-line chat loop.

Stage 6: each conversation is a thread saved by a SQLite checkpointer (memory.db next to this
file, gitignored), so the agent remembers earlier turns and a thread survives a restart.
Stage 7: the agent also keeps a profile per user in a SQLite store (profiles.db), across threads.
The user id is asked at start-up and passed as runtime context; the model never chooses it. A
thread belongs to the user who started it and is not resumed as someone else. An empty id runs
anonymously: no profile is read or written.

    python run.py                 # start a new thread
    python run.py <thread_id>     # resume a thread printed by an earlier run

Stage 11: before the agent runs a tool that changes something (save_to_library, remove_from_library,
export_bibliography) the graph pauses and the action is shown here. Answer `approve`, `reject <reason>`
(the agent is told and must say the action was not done), `edit` (correct the arguments call by call,
as JSON) or `later` (quit and leave it pending: it is saved in memory.db, so `python run.py <thread_id>`
asks again, even after a restart). While an approval is pending no other message is sent on the thread.

Stage 12: every turn (and every approval decision) is one line of the trace log (TRACE_LOG,
default eval/traces.jsonl): route, nodes, tool calls, tokens, latency, cost, events, status.

Commands: /new (fresh thread, same user), /state (what the checkpoint holds, including a pending
approval), /profile (what the store knows about you), /forget (delete your profile and start a
fresh thread, so the old conversation cannot re-create it), exit.
"""
import json
import re
import sys
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from app.config import load_deployed                    # Stage 16: the version config/deployed.json names
from app.graph import RECURSION_LIMIT, build_graph, pending_approval, repair_after_budget
from app.monitor import run_traced, trace_log_path   # Stage 12
from app.nodes import PROFILE_NAMESPACE, edited_calls
from app.state import Context
from app import tools as library_tools                 # Stage 14: /adopt (entries saved before per-user libraries)

HERE = Path(__file__).resolve().parent
DB, PROFILES = HERE / "memory.db", HERE / "profiles.db"


class TurnFailed(Exception):
    """Stage 12: a graph run ended with an error; the trace record holds the details."""


def describe(graph, thread: dict) -> str:
    snapshot = graph.get_state(thread)
    messages = snapshot.values.get("messages", [])
    history = sum(1 for _ in graph.get_state_history(thread))
    pending = f", next={snapshot.next}" if snapshot.next else ""
    total = sum(1 for _ in graph.checkpointer.list(thread))   # Stage 11: every namespace of the thread, the loop's included
    history = f"{history} parent + {total - history} loop"
    request = pending_approval(graph, thread)             # Stage 11
    if request:
        pending += f", pending approval: {len(request.get('tool_calls') or [])} action(s)"
    return f"{len(messages)} messages, intent={snapshot.values.get('intent')!r}, complexity={snapshot.values.get('complexity')!r}, {history} checkpoints{pending}"


# ---------------------------------------------------------------- Stage 11: the human decision
def show_request(request: dict) -> None:
    print("APPROVAL NEEDED:", request.get("question", "Approve these actions?"),
          "(each user has their own library; an anonymous session has none)")
    for i, line in enumerate(request.get("actions") or [], 1):
        print(f"  {i}. {line}")


def edit_calls(calls: list[dict]) -> list[dict] | None:
    """Ask for replacement arguments call by call (Enter keeps them, `drop` removes the call).
    Returns the edited calls, [] if all were dropped, None if the input ended."""
    edited = []
    for c in calls:
        print(f"  {c['name']} args: {json.dumps(c['args'], ensure_ascii=False)}")
        while True:
            try:
                raw = input("    new args as JSON (Enter = keep, drop = remove this call: it is then not run)> ").strip()
            except (EOFError, KeyboardInterrupt):
                return None
            if not raw:
                edited.append({"id": c["id"], "args": c["args"]})
                break
            if raw.lower() == "drop":
                break
            try:
                args = json.loads(raw)
            except ValueError:
                print("    not valid JSON")
                continue
            if not isinstance(args, dict):
                print("    the arguments must be a JSON object")
                continue
            edited.append({"id": c["id"], "args": args})
            break
    return edited


def ask_decision(request: dict) -> dict | None:
    """approve | reject [reason] | edit | later. None means: leave it pending and quit."""
    show_request(request)
    while True:
        try:
            raw = input("approve / reject [reason] / edit / later> ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        word, _, rest = raw.partition(" ")
        word = word.lower()                               # whole words only: nothing is approved by accident
        if word == "approve":
            return {"action": "approve"}
        if word == "reject":
            return {"action": "reject", "reason": rest.strip() or "no reason given"}
        if word == "later":
            return None
        if word == "edit":
            calls = edit_calls(request.get("tool_calls") or [])
            if calls is None:
                return None
            if not calls:
                return {"action": "reject", "reason": "every action was dropped in the edit"}
            if edited_calls(request.get("tool_calls") or [], calls) is None:   # the tool's schema refused the arguments
                print("    the edited arguments are not valid for that tool; nothing was sent")
                continue
            return {"action": "edit", "tool_calls": calls}
        print("type approve, reject <reason>, edit, or later")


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
    # Stage 16: the agent runs the DEPLOYED version (config/deployed.json, its sha checked); AGENT_CONFIG is for the
    # evaluation harness only and is ignored here, so an untested candidate can never be served by mistake
    agent_cfg, agent_sha, agent_path = load_deployed()
    graph = build_graph(checkpointer=saver, store=store, config=agent_cfg, config_sha=agent_sha, config_path=agent_path)
    print(f"config {agent_cfg.version} ({agent_path}, sha {agent_sha[:12]})")
    user_id = ask_user_id()
    # Stage 14: a named user is a student (their own library); an anonymous session is a guest: read-only tools,
    # no library. The role comes from here, never from what is typed in the chat.
    context = Context(user_id=user_id, role="student") if user_id else Context(user_id="", role="guest")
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
        legacy = [e for e in library_tools._library_read() if not e.get("owner")]
        if legacy:                                         # Stage 14: these belong to nobody since libraries became per user
            print(f"{len(legacy)} library entr{'y' if len(legacy) == 1 else 'ies'} saved before Stage 14 belong to no user; "
                  "type /adopt to move them into your library")
    else:
        print("anonymous: no profile is read or written this session, and the library tools are not available")
    print("(/new = fresh thread, /state = checkpoint, /profile, /forget, /adopt, exit)")

    TRACE = trace_log_path()                               # Stage 12
    print(f"(every turn is appended to {TRACE}; python eval/summary.py reads it)")

    def traced(inputs) -> dict:
        """Stage 12: one graph run of this thread (a request, an approval decision, or finishing a
        cut-off turn), recorded as one line of the trace log. Never raises for a graph error: the
        record's status says what happened."""
        return run_traced(graph, inputs, {**thread, "recursion_limit": RECURSION_LIMIT}, context=context, log=TRACE)

    def show(run: dict) -> None:
        """One line per traced run (a pause, a decision, a budget stop or an error included), with the
        run id that finds its record in the log."""
        if "run_id" not in run:                           # the start-up stand-in for a pause saved earlier
            return
        print(f"  [trace {run['status']}, {run['latency_s']:.1f}s, ${run['cost_usd'] or 0:.4f}, "
              f"{' -> '.join(n['node'] for n in run['nodes'] if '/' not in n['node']) or '-'}, "
              f"{len(run['tool_calls'])} tool call(s), run {run['run_id'][:8]}]")

    def settle(run: dict) -> str | None:
        """Stage 11: handle every pause of this turn. Returns the final reply, or None when the user
        chose `later` (the approval stays pending in the checkpoint; the program quits).
        Stage 12: each resume is its own traced run, so the log shows the pause and the decision."""
        show(run)
        while run["status"] == "interrupted":
            decision = ask_decision(run["interrupt"])
            if decision is None:
                print(f"left pending; resume with: python run.py {thread_id}")
                return None
            run = traced(Command(resume=decision))        # context= on the resume too: remember runs after the
            show(run)                                     # resumed turn and needs the user id
        if run["status"] == "budget":                     # Stage 5: the step budget ran out
            return repair_after_budget(graph, thread).content   # Stage 6: keep the thread usable
        if run["status"] == "error":
            raise TurnFailed(run["error"] + (f" (in node {run['failed_node']})" if run.get("failed_node") else ""))
        return run["answer"]

    def finish_cut_off_turn() -> str | None:
        """Stage 11: after an error, if the turn was cut off after an approved write ran (the loop's
        checkpoint holds the tool result, the parent still has a next node), finish it now, as at
        start-up, so the executed action reaches the thread and the student; otherwise the next
        question would start a new run and the write would be done but never reported."""
        if graph.get_state(thread).next and pending_approval(graph, thread) is None:
            try:
                return settle(traced(None))
            except Exception as exc:                      # noqa: BLE001
                print(f"agent> the turn could not be finished now ({exc}); it will be finished at the next "
                      f"start of this thread (if an approved action ran, it is reported then)")
        return None

    waiting = pending_approval(graph, thread)             # Stage 11: a pause left by an earlier session
    if waiting:
        snapshot = graph.get_state(thread)
        asked = next((m.content for m in reversed(snapshot.values.get("messages", [])) if m.type == "human"), "?")
        print(f"this thread has an approval waiting from an earlier session (thread {thread_id}, saved {snapshot.created_at}):")
        print(f"  your request was: {asked!r}")
        failed = False
        try:
            reply = settle({"status": "interrupted", "interrupt": waiting})
        except Exception as exc:                          # noqa: BLE001  the thread stays usable, as in the chat loop
            failed = True
            print(f"agent> error: {type(exc).__name__}: {exc}")
            reply = finish_cut_off_turn()
        if reply is None and not failed:
            sys.exit(0)                                   # `later`: the approval stays pending
        if reply is not None:
            print("agent>", reply)
    elif graph.get_state(thread).next:                    # Stage 11: a turn cut off mid-way (no pause saved: a crash).
        # Finishing it re-runs the cut-off node from the loop's own checkpoint; the write tools are
        # idempotent (saving a saved paper or re-writing the same file changes nothing), so this is safe.
        print(f"this thread has an unfinished turn (next: {graph.get_state(thread).next}); finishing it first")
        try:
            reply = settle(traced(None))
        except Exception as exc:                          # noqa: BLE001
            reply = None
            print(f"could not finish it ({type(exc).__name__}: {exc}); starting a fresh thread")
            thread_id, thread = new_thread()
        if reply is not None:
            print("agent>", reply)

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
        if question == "/adopt":                          # Stage 14: claim the entries saved before per-user libraries
            if not namespace:
                print("anonymous session: there is no library")
                continue
            with library_tools._library_lock():
                entries, problem = library_tools._library_load()
                if problem:
                    print(f"not changed: {problem}")
                    continue
                legacy = [e for e in entries if not e.get("owner")]
                if legacy and input(f"move {len(legacy)} unowned entr{'y' if len(legacy) == 1 else 'ies'} into {user_id}'s library? (y/n)> ").strip().lower() == "y":
                    library_tools._library_write([{**e, "owner": user_id} if not e.get("owner") else e for e in entries])
                    print(f"{len(legacy)} entr{'y' if len(legacy) == 1 else 'ies'} now in your library")
                else:
                    print("nothing changed")
            continue
        if question == "/forget":                         # Stage 14 relies on this
            store.delete(namespace, "profile")
            thread_id, thread = new_thread()              # the old thread could re-create the profile
            print(f"profile of {user_id} deleted; new thread {thread_id}")
            continue
        if not question:
            continue
        try:
            reply = settle(traced({"messages": [HumanMessage(question)]}))   # Stage 11: approve / reject / edit / later
        except Exception as exc:                          # one failed turn must not end the session (TurnFailed: the
            print(f"agent> error: {exc}")                 # record in the trace log says which node, tool or call failed)
            reply = finish_cut_off_turn()
            if reply is not None:
                print("agent>", reply)
            continue
        if reply is None:                                 # `later`: quit with the approval pending
            break
        print("agent>", reply)
