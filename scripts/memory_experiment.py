"""Stage 6 experiments.

    python scripts/memory_experiment.py recall    # one 4-turn conversation, three ways
    python scripts/memory_experiment.py tokens    # a 15-turn conversation, input tokens per turn,
                                                  # with trimming (20 messages) and without

Raw results: eval/results/stage06_recall.jsonl and eval/results/stage06_tokens.jsonl.
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.callbacks import UsageMetadataCallbackHandler   # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage          # noqa: E402
from langgraph.errors import GraphRecursionError                     # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph, pending_approval   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "results"

FOUR_TURNS = [
    {"text": "My name is Sara. I am writing my thesis on parameter-efficient fine-tuning of large language models.",
     "expect": None},
    {"text": "Which paper introduced LoRA? Give me its arXiv id.", "expect": "2106.09685"},
    {"text": "How many authors does that paper have?", "expect": "8"},          # needs turn 2
    {"text": "Remind me: what is my name and what is my thesis topic?", "expect": "Sara"},   # needs turn 1
]


def run_turn(graph, text: str, thread_id: str) -> dict:
    cb = UsageMetadataCallbackHandler()
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT, "callbacks": [cb]}
    t0 = time.perf_counter()
    before = len(graph.get_state(cfg).values.get("messages", [])) if graph.checkpointer else 0
    try:
        if getattr(graph, "checkpointer", None) and pending_approval(graph, cfg):   # Stage 11: a new message would
            return {"text": text, "answer": None, "error": "approval pending on this thread; turn skipped"}   # abandon the pause
        out = graph.invoke({"messages": [HumanMessage(text)]}, cfg)
        if "__interrupt__" in out:                        # Stage 11: the turn paused for an approval; nobody answers it here
            return {"text": text, "answer": None, "error": "approval requested; not answered here"}
        answer = out["messages"][-1].content
        n_state = len(out["messages"])
        tool_calls = [c["name"] for m in out["messages"][before:] for c in (getattr(m, "tool_calls", None) or [])]
    except GraphRecursionError:
        answer, n_state, tool_calls = STEP_BUDGET_MESSAGE, None, []
    usage = cb.usage_metadata.values()
    return {"answer": answer, "latency_s": round(time.perf_counter() - t0, 2),
            "input_tokens": sum(u["input_tokens"] for u in usage),
            "output_tokens": sum(u["output_tokens"] for u in usage),
            "messages_in_state": n_state, "tool_calls": tool_calls}


def recall():
    conditions = {
        "no_checkpointer": lambda: (build_graph(checkpointer=False), lambda: "none"),
        "same_thread": lambda: (build_graph(), (lambda tid=uuid.uuid4().hex: tid)),
        "new_thread_per_turn": lambda: (build_graph(), lambda: uuid.uuid4().hex),
    }
    rows = []
    for name, make in conditions.items():
        graph, thread_for_turn = make()
        print(f"\n=== {name}")
        for i, turn in enumerate(FOUR_TURNS, 1):
            tid = thread_for_turn()
            r = run_turn(graph, turn["text"], tid)
            recalled = (turn["expect"] in r["answer"]) if turn["expect"] else None
            rows.append({"condition": name, "turn": i, "text": turn["text"], "expect": turn["expect"],
                         "recalled": recalled, **r})
            print(f"[{i}] recalled={recalled} in={r['input_tokens']} state={r['messages_in_state']} :: {r['answer'][:160]}")
            if name == "same_thread" and i == 3:                       # the tutorial's inspection step
                cfg = {"configurable": {"thread_id": tid}}
                values = graph.get_state(cfg).values
                history = list(graph.get_state_history(cfg))
                print(f"    get_state().values after 3 turns: {len(values['messages'])} messages, "
                      f"intent={values.get('intent')!r}; get_state_history: {len(history)} checkpoints")
                rows.append({"condition": name, "turn": 3, "state_messages": len(values["messages"]),
                             "state_intent": values.get("intent"), "history_checkpoints": len(history)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage06_recall.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
    print(f"\nwrote {OUT / 'stage06_recall.jsonl'}")


def tokens():
    turns = [json.loads(l) for l in (ROOT / "eval" / "stage06_conversation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for setting in ("0", "20"):                                       # 0 = keep everything
        os.environ["MAX_HISTORY_MESSAGES"] = setting
        graph, tid = build_graph(), uuid.uuid4().hex
        print(f"\n=== MAX_HISTORY_MESSAGES={setting}")
        for turn in turns:
            r = run_turn(graph, turn["text"], tid)
            recalled = (turn["expect"] in r["answer"]) if turn.get("expect") else None
            rows.append({"trim": setting, **turn, "recalled": recalled, **r})
            print(f"[{turn['turn']:2d}] in={r['input_tokens']:5d} state={r['messages_in_state']} recalled={recalled} :: {r['answer'][:110]}")
    (OUT / "stage06_tokens.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                              encoding="utf-8")
    print(f"\nwrote {OUT / 'stage06_tokens.jsonl'}")


if __name__ == "__main__":
    {"recall": recall, "tokens": tokens}[sys.argv[1]]()
