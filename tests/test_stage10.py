"""Stage 10: the complexity router and the hybrid wiring. Offline tests use stubs for the model and the
agent loop; the measured langgraph 1.2.12 subgraph semantics the design relies on are pinned here."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START, END

from app import nodes
from app.graph import (AGENT_LIMIT, AGENT_ROUNDS, RECURSION_LIMIT, STEP_BUDGET_MESSAGE, SUBGRAPH_FOR_LEVEL, VERSIONS,
                       build_agent_graph, build_direct_graph, build_fixed, build_graph, build_hybrid, build_rag_graph,
                       build_version, make_run_agent)
from app.nodes import (COMPLEXITY_GUIDE, INTENT_GUIDE, LEVELS, UNCLASSIFIED, Intent, Routing, classify_complexity,
                       route_by_complexity)
from app.state import State


# ---------------------------------------------------------------- the router
def test_route_by_complexity_returns_the_level_or_complex():
    for level in LEVELS:
        assert route_by_complexity({"complexity": level}) == level
    assert route_by_complexity({}) == "complex"                       # missing: the safest architecture
    assert route_by_complexity({"complexity": "hard"}) == "complex"   # junk: idem


class StubClassifier:
    def __init__(self, result=None, raise_exc=None):
        self.result, self.raise_exc, self.seen = result, raise_exc, []

    def invoke(self, messages, config=None):
        self.seen.append((messages, config))
        if self.raise_exc:
            raise self.raise_exc
        return self.result


def test_classify_complexity_fills_both_labels_from_one_call(monkeypatch):
    stub = StubClassifier(Routing(level="predictable", intent="concept"))
    monkeypatch.setattr(nodes, "routing_classifier", stub)
    history = [HumanMessage("earlier"), AIMessage("ok"), HumanMessage("What does LoRA do?")]
    out = classify_complexity({"messages": history})                  # the tutorial's call shape: no config
    assert out == {"intent": "concept", "complexity": "predictable"}
    messages, _ = stub.seen[0]
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content.startswith(INTENT_GUIDE) and messages[0].content.endswith(COMPLEXITY_GUIDE)
    assert messages[1:] == history                                    # the Stage 3 window, unchanged


def test_classify_complexity_falls_back_to_complex(monkeypatch, capsys):
    monkeypatch.setattr(nodes, "routing_classifier", StubClassifier(None))          # refused structured output
    assert classify_complexity({"messages": [HumanMessage("q")]}) == {"intent": UNCLASSIFIED, "complexity": "complex"}
    monkeypatch.setattr(nodes, "routing_classifier", StubClassifier(raise_exc=RuntimeError("api down")))
    assert classify_complexity({"messages": [HumanMessage("q")]}) == {"intent": UNCLASSIFIED, "complexity": "complex"}
    assert "fell back to complex" in capsys.readouterr().err


def test_routing_schema_and_guide_name_the_three_levels():
    props = Routing.model_json_schema()["properties"]
    assert set(props) == {"level", "intent"}
    for level in ("simple", "predictable", "complex"):
        assert f"{level} =" in COMPLEXITY_GUIDE
    assert "If unsure" in COMPLEXITY_GUIDE                            # the tie-break rules are part of the guide


# ---------------------------------------------------------------- the wiring
def test_hybrid_wiring_routes_each_level_to_its_architecture():
    g = build_graph(checkpointer=False).get_graph()
    edges = {(e.source, e.target, e.data) for e in g.edges}
    for level, node in SUBGRAPH_FOR_LEVEL.items():
        assert ("classify_complexity", node, level) in edges
        assert (node, "remember", None) in edges
    assert ("__start__", "input_guard", None) in edges and ("input_guard", "load_profile", None) in edges and ("load_profile", "classify_complexity", None) in edges   # Stage 14: input_guard first
    with pytest.raises(ValueError):
        build_hybrid(memory=True, complex_route="magic")


def test_versions_differ_from_the_hybrid_by_exactly_the_classifier():
    hybrid = set(build_version("hybrid").get_graph().nodes) - {"__start__", "__end__"}
    assert hybrid == {"classify_complexity", "direct_answer", "workflow", "agent"}
    for name, node in VERSIONS.items():
        single = set(build_version(name).get_graph().nodes) - {"__start__", "__end__"}
        assert single == {node}, name
        if node in hybrid:
            # the single version lacks the classifier and the two other architectures, nothing else ...
            assert hybrid - single == {"classify_complexity"} | (set(SUBGRAPH_FOR_LEVEL.values()) - {node})
            # ... and the shared node is built the same way in both graphs
            a, b = build_version(name).nodes[node].bound, build_version("hybrid").nodes[node].bound
            assert type(a) is type(b)
            if node == "agent":
                assert a.func.__qualname__ == b.func.__qualname__ == "make_run_agent.<locals>.run_agent"
                cells = lambda f: [c.cell_contents for c in f.func.__closure__]
                ga, gb = (next(c for c in cells(f) if hasattr(c, "get_graph")) for f in (a, b))
                assert set(ga.get_graph().nodes) == set(gb.get_graph().nodes)                # the same loop ...
                assert [c for c in cells(a) if isinstance(c, int)] == [c for c in cells(b) if isinstance(c, int)] == [AGENT_LIMIT]   # ... under the same budget
            else:
                assert a.output_channels == b.output_channels                                   # the same output schema ...
                assert set(a.get_graph().nodes) == set(b.get_graph().nodes)                      # ... nodes ...
                assert {(e.source, e.target) for e in a.get_graph().edges} == {(e.source, e.target) for e in b.get_graph().edges}   # ... and edges
    assert "load_profile" not in hybrid and "remember" not in hybrid   # memory excluded from every version
    with pytest.raises(ValueError):
        build_version("mystery")
    with pytest.raises(ValueError):
        build_fixed("mystery")


def test_subgraph_checkpointing_contract():
    """The direct and RAG subgraphs (used directly as nodes) never checkpoint; the agent loop inherits
    the main graph's saver since Stage 11 so that an approval pause inside it can be resumed."""
    for builder in (build_direct_graph, build_rag_graph):
        assert builder().checkpointer is False, builder.__name__
    assert build_agent_graph().checkpointer is None


# ---------------------------------------------------------------- the agent wrapper and its budget
def calls_then_answers(n_rounds, tool="get_paper", args=None):
    """An agent node that calls one tool n_rounds times, then answers (as in tests/test_stage09.py)."""
    args = args or {"arxiv_id": "2106.09685"}
    def node(state: State) -> dict:
        n = sum(1 for m in state["messages"] if getattr(m, "tool_calls", None))
        if n < n_rounds:
            return {"messages": [AIMessage("", tool_calls=[{"name": tool, "args": args, "id": f"c{n}"}])]}
        return {"messages": [AIMessage(f"done after {n} rounds")]}
    return node


def no_unanswered_tool_calls(messages):
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return all(c["id"] in answered for m in messages for c in (getattr(m, "tool_calls", None) or []))


def test_agent_budget_is_five_rounds():
    assert AGENT_ROUNDS == 5 and AGENT_LIMIT == 2 + 2 * AGENT_ROUNDS == 12
    history = [HumanMessage("older"), AIMessage("older answer"), HumanMessage("q")]
    five = make_run_agent(build_agent_graph(calls_then_answers(5)))({"messages": history})["messages"]
    assert five[-1].content == "done after 5 rounds" and len(five) == 1 + 2 * 5    # only the NEW messages come back
    assert sum(1 for m in five if isinstance(m, ToolMessage)) == 5 and "LoRA" in five[1].content   # the real offline tool ran
    six = make_run_agent(build_agent_graph(calls_then_answers(6)))({"messages": history})["messages"]
    assert six[-1].content.startswith(STEP_BUDGET_MESSAGE)
    assert "What the tools found" in six[-1].content and "get_paper:" in six[-1].content
    assert no_unanswered_tool_calls(six)                              # the thread stays usable (Stage 6 repair not needed)


def test_budget_note_omits_tool_error_payloads(monkeypatch):
    """The tools report failures as {"error": ...} with status 'success' (Stage 5); the budget note
    must not present them as something the tools found."""
    from app import tools
    monkeypatch.setattr(tools, "_s2_get", lambda arxiv_id: {"error": "rate_limited"})
    six = make_run_agent(build_agent_graph(calls_then_answers(6, "get_citation_count", {"arxiv_id": "0000.00000"})))(
        {"messages": [HumanMessage("q")]})["messages"]
    assert six[-1].content.startswith(STEP_BUDGET_MESSAGE)
    assert all(isinstance(m, ToolMessage) and "error" in m.content for m in six[1:-1:2])   # every round failed
    assert "What the tools found" not in six[-1].content and "error" not in six[-1].content
    assert no_unanswered_tool_calls(six)


def test_raw_loop_node_rides_the_parent_limit_and_aborts_the_run():
    """Measured semantics that motivate the wrapper: a compiled loop added directly as a node runs
    under the parent's recursion_limit with its own counter, and its budget error aborts the parent."""
    def parent_with(node):
        b = StateGraph(State)
        b.add_node("agent", node)
        b.add_node("after", lambda s: {"complexity": "ran"})       # stands in for remember
        b.add_edge(START, "agent"); b.add_edge("agent", "after"); b.add_edge("after", END)
        return b.compile()
    cfg = {"recursion_limit": RECURSION_LIMIT}
    raw_ok = parent_with(build_agent_graph(calls_then_answers(6))).invoke({"messages": [HumanMessage("q")]}, cfg)
    assert raw_ok["messages"][-1].content == "done after 6 rounds"   # six rounds fit under 14: more than the Stage 5 budget
    with pytest.raises(GraphRecursionError):
        parent_with(build_agent_graph(calls_then_answers(7))).invoke({"messages": [HumanMessage("q")]}, cfg)
    wrapped = parent_with(make_run_agent(build_agent_graph(calls_then_answers(7)))).invoke({"messages": [HumanMessage("q")]}, cfg)
    assert wrapped["messages"][-1].content.startswith(STEP_BUDGET_MESSAGE) and wrapped["complexity"] == "ran"


def test_deployed_graph_runs_offline_end_to_end_and_the_thread_survives_a_budget_stop(monkeypatch):
    import app.graph as graph_module
    monkeypatch.setattr(nodes, "routing_classifier", StubClassifier(Routing(level="complex", intent="paper_lookup")))
    monkeypatch.setattr(graph_module, "build_agent_graph", lambda node=None: build_agent_graph(calls_then_answers(6)))
    g = build_graph()                                                 # InMemorySaver, anonymous: remember makes no model call
    thread = {"configurable": {"thread_id": "t10"}, "recursion_limit": RECURSION_LIMIT}
    out = g.invoke({"messages": [HumanMessage("How many authors does LoRA have?")]}, thread)
    assert out["complexity"] == "complex" and out["intent"] == "paper_lookup"
    assert out["messages"][-1].content.startswith(STEP_BUDGET_MESSAGE)
    assert g.get_state(thread).next == ()                             # the run finished: remember ran after the budget stop
    assert no_unanswered_tool_calls(out["messages"])
    again = g.invoke({"messages": [HumanMessage("and now?")]}, thread)   # the thread takes the next turn
    assert again["messages"][-1].content.startswith("done after")      # the stub sees six earlier calls and answers at once


def test_direct_and_workflow_subgraphs_write_back_once(monkeypatch):
    """A compiled subgraph used as a node returns its whole state as the parent's update: messages
    dedupe by id, but an additive channel (past_steps) would double; the subgraphs' output schema
    limits what comes back to messages and retrieved_docs."""
    class FakeModel:
        def invoke(self, messages, config=None): return AIMessage("one answer")
    monkeypatch.setattr(nodes, "model", FakeModel())
    monkeypatch.setattr(nodes, "retrieve_docs", lambda q: [{"source": "2106.09685", "text": "LoRA freezes the weights"}])
    for level, node in (("simple", "direct_answer"), ("predictable", "workflow")):
        monkeypatch.setattr(nodes, "routing_classifier", StubClassifier(Routing(level=level, intent="other")))
        out = build_version("hybrid").invoke({"messages": [HumanMessage("q")], "past_steps": [("s", "r")]},
                                             {"recursion_limit": RECURSION_LIMIT})
        assert [m.type for m in out["messages"]] == ["human", "ai"], node      # no duplicate from the subgraph node
        assert out["past_steps"] == [("s", "r")], node                        # not appended to itself
        assert out["complexity"] == level
        if level == "predictable":
            assert out["retrieved_docs"][0]["source"] == "2106.09685"


def test_scripts_report_the_agents_budget_stop(monkeypatch):
    """Since Stage 10 the loop's budget error is caught inside its node, so inspect_graph.py and
    run_questions.py must read the budget message rather than wait for GraphRecursionError."""
    import importlib.util
    from pathlib import Path
    import app.graph as graph_module
    monkeypatch.setattr(nodes, "routing_classifier", StubClassifier(Routing(level="complex", intent="paper_lookup")))
    monkeypatch.setattr(graph_module, "build_agent_graph", lambda node=None: build_agent_graph(calls_then_answers(6)))
    root = Path(__file__).resolve().parents[1]
    scripts = {}
    for name in ("inspect_graph", "run_questions"):
        spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
        scripts[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scripts[name])
    lines = []
    res = scripts["inspect_graph"].stream_run(build_graph(), "How many authors does LoRA have?", out=lines.append)
    assert res["budget_exceeded"] is True and res["answer"].startswith(STEP_BUDGET_MESSAGE)
    assert any("step budget" in l for l in lines)
    row = scripts["run_questions"].run_one(build_graph(), "How many authors does LoRA have?")
    assert row["budget_exceeded"] is True and row["answer"].startswith(STEP_BUDGET_MESSAGE)
    assert len(row["tool_calls"]) == 6 and row["nodes"][-1] == "output_guard"   # Stage 14: output_guard is the last node
    # a stop of the PARENT graph (a tiny recursion limit) is reported as that, not as the agent's budget
    lines = []
    res = scripts["inspect_graph"].stream_run(build_graph(), "How many authors does LoRA have?", recursion_limit=2, out=lines.append)
    assert res["budget_exceeded"] is True and any("step budget of 2 reached" in l for l in lines)
    assert not any("AGENT_LIMIT" in l for l in lines)


# ---------------------------------------------------------------- live
@pytest.mark.live
@pytest.mark.parametrize("text, level", [
    ("Hello! Could you help me with my literature review this week?", "simple"),
    ("Explain what positional encoding does in the transformer and why it is needed.", "predictable"),
    ("How many authors does the GPT-3 paper have, and who is the first?", "complex"),
])
def test_complexity_router(text, level):
    # Three requests outside eval/stage10_requests.jsonl (the held-out measurement set). The router is
    # called directly (the tutorial's shape) so that a tool or loop problem cannot mask its result, and
    # the intent must be a real label: the failure fallback also answers "complex".
    out = classify_complexity({"messages": [HumanMessage(text)]})
    assert out["complexity"] == level
    assert out["intent"] != UNCLASSIFIED and out["intent"] in Intent.__args__
