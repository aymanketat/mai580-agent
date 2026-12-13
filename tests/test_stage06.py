import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph, repair_after_budget
from app.nodes import recent
from app.state import State


def thread(tid: str) -> dict:
    return {"configurable": {"thread_id": tid}, "recursion_limit": RECURSION_LIMIT}


@pytest.mark.live
def test_memory_within_thread():
    graph = build_graph()
    cfg = thread("t-test-" + uuid.uuid4().hex[:8])
    graph.invoke({"messages": [HumanMessage("My name is Sara.")]}, cfg)
    out = graph.invoke({"messages": [HumanMessage("What is my name?")]}, cfg)
    assert "Sara" in out["messages"][-1].content


@pytest.mark.live
def test_new_thread_forgets():
    graph = build_graph()
    graph.invoke({"messages": [HumanMessage("My name is Sara.")]}, thread("a"))
    out = graph.invoke({"messages": [HumanMessage("What is my name?")]}, thread("b"))
    assert "Sara" not in out["messages"][-1].content


# ---- offline: the trimming window ----
def _tool_round(i: int, n_calls: int) -> list:
    calls = [{"name": "ping", "args": {"x": "a"}, "id": f"c{i}-{k}"} for k in range(n_calls)]
    return [AIMessage(content="", tool_calls=calls)] + [ToolMessage("pong", tool_call_id=c["id"]) for c in calls]


def test_recent_window_starts_on_a_human_and_keeps_tool_pairs(monkeypatch):
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "6")
    msgs = [HumanMessage("q1"), AIMessage("a1"), HumanMessage("q2")] + _tool_round(2, 1) + [AIMessage("a2"),
            HumanMessage("q3"), AIMessage("a3")]
    window = recent(msgs)
    assert isinstance(window[0], HumanMessage) and len(window) <= 6
    for i, m in enumerate(window):                        # every tool call in the window is answered inside it
        for c in getattr(m, "tool_calls", None) or []:
            assert any(isinstance(t, ToolMessage) and t.tool_call_id == c["id"] for t in window[i + 1:])


def test_recent_never_empty_and_never_cuts_the_current_turn(monkeypatch):
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "20")
    msgs = [HumanMessage("old"), AIMessage("old reply"), HumanMessage("find many papers")]
    for i in range(5):                                    # five rounds of four parallel tool calls = 25 messages
        msgs += _tool_round(i, 4)
    window = recent(msgs)
    assert window, "the model must never receive an empty history"
    assert window[0].content == "find many papers"        # the current turn is kept whole
    assert len(window) == 26 and sum(isinstance(m, ToolMessage) for m in window) == 20


def test_recent_drops_an_unanswered_tool_call(monkeypatch):
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "20")
    dangling = AIMessage(content="", tool_calls=[{"name": "ping", "args": {}, "id": "lost"}])
    msgs = [HumanMessage("q1"), dangling, HumanMessage("q2")]
    assert recent(msgs) == [HumanMessage("q1"), HumanMessage("q2")]


def test_recent_tolerates_bad_setting(monkeypatch):
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "abc")
    msgs = [HumanMessage(f"q{i}") for i in range(30)]
    assert len(recent(msgs)) == 20                        # falls back to the default
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "0")
    assert len(recent(msgs)) == 30                        # 0 keeps everything


@pytest.mark.parametrize("limit", [4, 5])    # stop after the tools node, or after a dangling agent call
def test_budget_repair_keeps_the_thread_usable(limit):
    """A stubbed agent that always calls a tool hits the budget; after repair the thread has no
    pending step and ends with the fallback reply, whichever node the budget stopped on."""
    @tool
    def ping(x: str) -> str:
        """Return pong."""
        return "pong"

    def always_call(state: State) -> dict:
        n = len(state["messages"])
        return {"messages": [AIMessage(content="", tool_calls=[{"name": "ping", "args": {"x": "a"}, "id": f"c{n}"}])]}

    builder = StateGraph(State)
    builder.add_node("agent", always_call)
    builder.add_node("tools", ToolNode([ping]))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    graph = builder.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": f"budget-{limit}"}, "recursion_limit": limit}
    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [HumanMessage("loop")]}, cfg)
    assert graph.get_state(cfg).next in {("tools",), ("agent",)}   # stopped mid-turn
    shown = repair_after_budget(graph, cfg)
    snapshot = graph.get_state(cfg)
    assert snapshot.next == ()                            # the turn is closed
    assert shown.content == STEP_BUDGET_MESSAGE
    assert snapshot.values["messages"][-1].content == STEP_BUDGET_MESSAGE
    assert all(not (m.type == "ai" and m.tool_calls) or
               any(isinstance(t, ToolMessage) and t.tool_call_id == c["id"] for c in m.tool_calls for t in snapshot.values["messages"])
               for m in snapshot.values["messages"])      # every tool call now has a result


def test_a_run_that_finishes_exactly_at_the_limit_keeps_its_answer():
    """LangGraph raises when the step count reaches the limit even if the graph finished;
    the repair must then return the real answer, not the budget message."""
    def a(state: State) -> dict:
        return {"messages": [AIMessage("step a")]}

    def b(state: State) -> dict:
        return {"messages": [AIMessage("the real answer")]}

    builder = StateGraph(State)
    builder.add_node("a", a)
    builder.add_node("b", b)
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    builder.add_edge("b", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "exact"}, "recursion_limit": 2}
    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [HumanMessage("go")]}, cfg)
    assert graph.get_state(cfg).next == ()                # it had finished
    shown = repair_after_budget(graph, cfg)
    assert shown.content == "the real answer"
    assert graph.get_state(cfg).values["messages"][-1].content == "the real answer"   # nothing appended


# ---- offline ----
def test_checkpointer_is_configurable():
    assert isinstance(build_graph().checkpointer, InMemorySaver)      # default: memory for this process
    assert build_graph(checkpointer=False).checkpointer is None       # Stage 5 behaviour, for experiments
    saver = InMemorySaver()
    assert build_graph(checkpointer=saver).checkpointer is saver


def test_what_a_checkpoint_contains():
    """No model: a one-node graph shows what get_state and get_state_history return."""
    def reply(state: State) -> dict:
        return {"messages": [AIMessage(f"reply {len(state['messages'])}")]}

    builder = StateGraph(State)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    cfg = thread("t")
    for i in range(3):
        graph.invoke({"messages": [HumanMessage(f"turn {i + 1}")]}, cfg)

    snapshot = graph.get_state(cfg)
    assert len(snapshot.values["messages"]) == 6                      # 3 questions + 3 replies kept
    assert snapshot.config["configurable"]["thread_id"] == "t"
    assert "checkpoint_id" in snapshot.config["configurable"]        # each checkpoint has an id
    assert snapshot.metadata["step"] >= 1 and snapshot.next == ()     # the run finished
    history = list(graph.get_state_history(cfg))
    assert len(history) > 3                                           # one checkpoint per step, not per turn
    assert len(history[-1].values.get("messages", [])) == 0           # the oldest is the empty start
    assert graph.get_state(thread("other")).values == {}              # another thread knows nothing
