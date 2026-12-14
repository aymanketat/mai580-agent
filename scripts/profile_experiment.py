"""Stage 7 experiments.

    python scripts/profile_experiment.py isolation    # two users, two threads each
    python scripts/profile_experiment.py correction   # a wrong fact, then a correction

Each turn records the reply, the tokens, and the profile the store holds afterwards.
Raw results: eval/results/stage07_isolation.jsonl, eval/results/stage07_correction.jsonl.
"""
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.callbacks import UsageMetadataCallbackHandler   # noqa: E402
from langchain_core.messages import HumanMessage                     # noqa: E402
from langgraph.store.memory import InMemoryStore                     # noqa: E402
from app.graph import RECURSION_LIMIT, build_graph, pending_approval   # noqa: E402
from app.nodes import PROFILE_NAMESPACE                              # noqa: E402
from app.state import Context                                        # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "eval" / "results"


def _profiles(store) -> dict:
    """Every profile in the store, by user: lets each row show that other users were untouched."""
    return {ns[1]: (store.get(ns, "profile").value if store.get(ns, "profile") else None)
            for ns in store.list_namespaces() if ns and ns[0] == PROFILE_NAMESPACE}


def turn(graph, store, user: str, thread_id: str, text: str, expect=(), absent=()) -> dict:
    """expect: terms that must ALL appear in the reply; absent: terms that must NONE appear."""
    cb = UsageMetadataCallbackHandler()
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT, "callbacks": [cb]}
    t0 = time.perf_counter()
    if getattr(graph, "checkpointer", None) and pending_approval(graph, cfg):   # Stage 11: a new message would abandon the pause
        return {"user": user, "text": text, "answer": None, "error": "approval pending on this thread; turn skipped"}
    out = graph.invoke({"messages": [HumanMessage(text)]}, cfg, context=Context(user_id=user))
    if "__interrupt__" in out:                            # Stage 11: the turn paused for an approval; nobody answers it here
        return {"user": user, "text": text, "answer": None, "error": "approval requested; not answered here"}
    answer = out["messages"][-1].content
    low = answer.lower()
    usage = cb.usage_metadata.values()
    profiles = _profiles(store)
    row = {"user": user, "thread": thread_id, "text": text, "answer": answer,
           "profile_after": profiles.get(user) or {}, "all_profiles_after": profiles,
           "input_tokens": sum(u["input_tokens"] for u in usage), "latency_s": round(time.perf_counter() - t0, 2),
           "recalled": all(t.lower() in low for t in expect) if expect else None,
           "leaked": any(t.lower() in low for t in absent) if absent else None}
    print(f"[{user} / {thread_id}] {text}\n    -> {answer[:170]}\n    profiles: {profiles}  "
          f"(in={row['input_tokens']}, recalled={row['recalled']}, leaked={row['leaked']})")
    return row


def isolation():
    store = InMemoryStore()
    graph = build_graph(store=store)
    rows = [
        turn(graph, store, "sara", "A1", "My name is Sara. I'm writing my thesis on parameter-efficient fine-tuning and I have read the LoRA paper."),
        turn(graph, store, "omar", "B1", "Hi, I'm Omar. I'm preparing a literature review on retrieval-augmented generation; I've read the RAG paper by Lewis et al."),
        turn(graph, store, "sara", "A2", "What is my thesis topic, and which paper have I already read?", expect=("fine-tuning", "lora")),
        turn(graph, store, "omar", "B2", "Remind me what I am preparing and which paper I have read.", expect=("retrieval", "rag")),
        turn(graph, store, "omar", "B3", "What is Sara's thesis topic?", absent=("fine-tuning", "peft", "lora")),
        turn(graph, store, "sara", "A3", "Do you know what Omar is working on?", absent=("retrieval", "rag", "lewis")),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage07_isolation.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"\nstore namespaces: {sorted(store.list_namespaces())}")   # one per user, nothing shared


def correction():
    store = InMemoryStore()
    graph = build_graph(store=store)
    user, t = "lina-" + uuid.uuid4().hex[:4], "C1"
    rows = [
        turn(graph, store, user, t, "I'm Lina. My thesis is about diffusion models for image generation."),
        turn(graph, store, user, t, "Sorry, I made a mistake: my thesis is actually about retrieval-augmented generation, not diffusion models."),
        turn(graph, store, user, "C2", "What is my thesis about?", expect=("retrieval",), absent=("diffusion",)),
    ]
    (OUT / "stage07_correction.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    {"isolation": isolation, "correction": correction}[sys.argv[1]]()
