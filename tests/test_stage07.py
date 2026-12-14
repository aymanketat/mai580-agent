import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.store.memory import InMemoryStore

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

import app.nodes as nodes
from app.graph import RECURSION_LIMIT, build_graph
from app.nodes import PROFILE_NAMESPACE, Profile, load_profile, merge_profile, profile_note, remember
from app.state import Context


def thread(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}, "recursion_limit": RECURSION_LIMIT}


@pytest.mark.live
def test_profile_survives_new_thread():
    graph = build_graph()
    ctx = Context(user_id="u1-" + uuid.uuid4().hex[:6])
    graph.invoke({"messages": [HumanMessage("My name is Sara. My thesis topic is parameter-efficient "
                                            "fine-tuning and I have read the LoRA paper.")]}, thread("x1"), context=ctx)
    out = graph.invoke({"messages": [HumanMessage("What is my thesis topic and which papers have I read?")]},
                       thread("x2"), context=ctx)
    reply = out["messages"][-1].content
    assert "fine-tuning" in reply.lower() and "lora" in reply.lower()


@pytest.mark.live
def test_users_are_isolated():
    graph = build_graph()
    a, b = Context(user_id="a-" + uuid.uuid4().hex[:6]), Context(user_id="b-" + uuid.uuid4().hex[:6])
    graph.invoke({"messages": [HumanMessage("My name is Sara.")]}, thread("a1"), context=a)
    out = graph.invoke({"messages": [HumanMessage("What is my name?")]}, thread("b1"), context=b)
    assert "Sara" not in out["messages"][-1].content


# ---- offline ----
class _Runtime:
    def __init__(self, store, user_id=None):
        self.store = store
        self.context = Context(user_id=user_id) if user_id else None


def test_graph_wiring_for_memory():
    # Stage 10 replaced classify (intent router) by classify_complexity and the answer nodes by the
    # three architecture nodes; the memory contract is unchanged: load_profile first, every final
    # answer through remember, nothing straight to END.
    g = build_graph().get_graph()
    edges = {(e.source, e.target) for e in g.edges}
    # Stage 14: input_guard now runs before load_profile, and output_guard after remember (a blocked request goes
    # input_guard -> refuse -> END and never reaches the memory nodes)
    assert ("__start__", "input_guard") in edges and ("input_guard", "load_profile") in edges
    assert ("load_profile", "classify_complexity") in edges
    for node in ("direct_answer", "workflow", "agent"):
        assert (node, "remember") in edges, node
        assert (node, "__end__") not in edges, node          # every final answer passes through remember
    assert ("remember", "output_guard") in edges and ("output_guard", "__end__") in edges   # Stage 14
    planner = {(e.source, e.target) for e in build_graph(complex_route="planner").get_graph().edges}
    assert ("plan_execute", "remember") in planner


def test_load_profile_reads_the_users_namespace_only():
    store = InMemoryStore()
    store.put((PROFILE_NAMESPACE, "u1"), "profile", {"name": "Sara", "topic": "PEFT"})
    assert load_profile({}, _Runtime(store, "u1")) == {"profile": {"name": "Sara", "topic": "PEFT"}, "user_id": "u1"}
    assert load_profile({}, _Runtime(store, "u2")) == {"profile": {}, "user_id": "u2"}   # another user
    assert load_profile({}, _Runtime(store)) == {"profile": {}}                # anonymous run: no owner recorded
    assert load_profile({}, _Runtime(None, "u1")) == {"profile": {}}           # no store configured


def _stub_extractor(monkeypatch, result, calls):
    class E:
        def invoke(self, msgs):
            calls.append(msgs)
            if isinstance(result, Exception):
                raise result
            return result
    monkeypatch.setattr(nodes, "extractor", E())


class _CountingStore(InMemoryStore):
    """InMemoryStore uses __slots__, so count writes in a subclass instead of patching put()."""
    def __init__(self):
        super().__init__()
        self.writes = []

    def put(self, *args, **kwargs):
        self.writes.append(args)
        return super().put(*args, **kwargs)


def _counting_store():
    store = _CountingStore()
    return store, store.writes


def test_remember_merges_and_writes_only_on_change(monkeypatch):
    store, writes = _counting_store()
    rt = _Runtime(store, "u1")
    calls = []
    _stub_extractor(monkeypatch, Profile(name="Sara", topic="PEFT", papers_read=["LoRA"]), calls)
    state = {"messages": [HumanMessage("My name is Sara, I work on PEFT and read LoRA."), AIMessage("Noted.")]}
    assert remember(state, rt) == {}
    assert store.get((PROFILE_NAMESPACE, "u1"), "profile").value == {
        "name": "Sara", "topic": "PEFT", "papers_read": ["LoRA"]}          # empty fields are not stored
    assert store.get((PROFILE_NAMESPACE, "u2"), "profile") is None             # nothing leaks to u2
    remember(state, rt)                                                        # same facts again
    assert len(writes) == 1                                                    # not rewritten
    assert "Current profile of the student: {'name': 'Sara'" in calls[-1][0].content   # old profile shown
    assert remember(state, _Runtime(store)) == {} and len(calls) == 2         # anonymous: no extraction


def test_extractor_sees_only_the_students_messages(monkeypatch):
    """A turn with three tool rounds: the extractor input must hold the student's words and no
    tool output, however the trimming window happens to fall."""
    calls = []
    _stub_extractor(monkeypatch, Profile(), calls)
    msgs = [HumanMessage("I'm Sara. How many citations does the LoRA paper have?")]
    for i in range(3):
        msgs += [AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": f"c{i}"}]),
                 ToolMessage("catalogue text that must not reach memory", tool_call_id=f"c{i}")]
    msgs.append(AIMessage("It has 24,778 citations."))
    remember({"messages": msgs}, _Runtime(InMemoryStore(), "u1"))
    sent = calls[0][1:]                                                        # after the instructions
    assert all(isinstance(m, HumanMessage) for m in sent) and sent[-1].content.startswith("I'm Sara")


def test_remember_is_best_effort(monkeypatch):
    store, writes = _counting_store()
    rt = _Runtime(store, "u1")
    state = {"messages": [HumanMessage("thanks")]}
    _stub_extractor(monkeypatch, RuntimeError("API down"), [])
    assert remember(state, rt) == {}                                           # no exception escapes
    _stub_extractor(monkeypatch, None, [])
    assert remember(state, rt) == {}
    _stub_extractor(monkeypatch, Profile(), [])                                # nothing learned
    assert remember(state, rt) == {} and writes == []                          # an empty profile is never written


def test_merge_keeps_facts_the_extractor_omits_and_applies_corrections():
    old = {"name": "Sara", "topic": "diffusion", "papers_read": ["LoRA"], "preferences": []}
    assert merge_profile(old, Profile().model_dump()) == old                   # omission keeps everything
    corrected = merge_profile(old, Profile(topic="RAG").model_dump())
    assert corrected["topic"] == "RAG" and corrected["name"] == "Sara" and corrected["papers_read"] == ["LoRA"]


def test_resumed_thread_records_its_owner():
    """load_profile writes the user_id into the thread state, which run.py checks before resuming."""
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "owned"}}
    graph.update_state(cfg, load_profile({}, _Runtime(InMemoryStore(), "sara")), as_node="load_profile")
    assert graph.get_state(cfg).values["user_id"] == "sara"


def test_profile_note_only_when_something_is_known():
    assert profile_note({"profile": {}}) == ""
    assert profile_note({}) == ""
    note = profile_note({"profile": {"name": "Sara", "topic": None, "papers_read": [], "preferences": ["APA"]}})
    assert "'name': 'Sara'" in note and "'preferences': ['APA']" in note and "topic" not in note
