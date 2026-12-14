"""Stage 11: human oversight. The offline tests drive the real loop (the approval node, the real
ToolNode with the offline library tools, the hybrid wiring) with a scripted agent node and a stubbed
classifier, so no model is called; the library and the exports live in a temporary directory
(conftest). The langgraph 1.2.12 facts the design relies on are pinned here as measured. The last
test is the tutorial's and needs the model."""
import json
import os
import sqlite3

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app import nodes, planning, tools
from app.graph import AGENT_LIMIT, STEP_BUDGET_MESSAGE, build_agent_graph, build_graph, build_version, make_run_agent, pending_approval
from app.nodes import APPROVAL_QUESTION, REJECTED_PREFIX, Routing, _text, approval, approval_request, edited_calls, route_after_agent
from app.planning import build_planner_graph, build_react_graph, make_plan_execute
from app.state import Context, State
from app.tools import TOOLS, WRITE_TOOLS

LORA, ATTN, REACT = "2106.09685", "1706.03762", "2210.03629"


def call(name, args, cid="c0"):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def scripted_agent(plan, counter=None):
    """An agent node that emits the batches in `plan` one per round, then answers with what it saw."""
    def node(state: State) -> dict:
        if counter is not None:
            counter["agent"] = counter.get("agent", 0) + 1
        turn = []                                         # this turn: since the student's last message
        for m in reversed(state["messages"]):
            if isinstance(m, HumanMessage):
                break
            turn.append(m)
        n = sum(1 for m in turn if getattr(m, "tool_calls", None))
        if n < len(plan):
            return {"messages": [AIMessage("", tool_calls=plan[n])]}
        results = [m for m in turn if isinstance(m, ToolMessage)]
        rejected = sum(1 for m in results if m.content.startswith(REJECTED_PREFIX))
        return {"messages": [AIMessage(f"done: {len(results)} results, {rejected} rejected")]}
    return node


def parent_with(node, checkpointer=None):
    """The deployed shape around the loop: a wrapper node then a node that must still run after a pause."""
    b = StateGraph(State)
    b.add_node("agent", node)
    b.add_node("remember", lambda s: {"analysis": "remembered"})
    b.add_edge(START, "agent")
    b.add_edge("agent", "remember")
    b.add_edge("remember", END)
    return b.compile(checkpointer=checkpointer or InMemorySaver())


def loop_in_parent(plan, counter=None, checkpointer=None):
    return parent_with(make_run_agent(build_agent_graph(scripted_agent(plan, counter))), checkpointer)


def cfg(thread="t"):
    return {"configurable": {"thread_id": thread}}


def library():
    return [e["arxiv_id"] for e in tools._library_read()]


SAVE_LORA = [call("save_to_library", {"arxiv_id": LORA, "tags": ["peft"]})]


# ---------------------------------------------------------------- what is a write tool
def test_write_tools_are_declared_in_code_and_by_docstring():
    by_doc = {t.name for t in TOOLS if t.description.startswith("WRITES:")}
    assert by_doc == set(WRITE_TOOLS) == {"save_to_library", "remove_from_library", "export_bibliography"}
    assert "list_library" not in WRITE_TOOLS and len(TOOLS) == 10


def test_route_after_agent():
    assert route_after_agent({"messages": [AIMessage("plain answer")]}) == END
    assert route_after_agent({"messages": [AIMessage("", tool_calls=[call("get_paper", {"arxiv_id": LORA})])]}) == "tools"
    assert route_after_agent({"messages": [AIMessage("", tool_calls=SAVE_LORA)]}) == "approval"
    mixed = [call("get_paper", {"arxiv_id": LORA}, "c0"), call("export_bibliography", {"arxiv_ids": [LORA]}, "c1")]
    assert route_after_agent({"messages": [AIMessage("", tool_calls=mixed)]}) == "approval"


def test_approval_request_is_pure_and_readable():
    last = AIMessage("", tool_calls=SAVE_LORA)
    request = approval_request(last)
    assert request["question"] == APPROVAL_QUESTION and len(request["tool_calls"]) == 1
    assert "LoRA" in request["actions"][0] and "peft" in request["actions"][0]
    assert request["tool_calls"][0] == {"id": "c0", "name": "save_to_library", "args": {"arxiv_id": LORA, "tags": ["peft"]}}
    assert approval_request(last) == request and library() == []       # no side effect


def test_edited_calls_are_validated_against_the_batch():
    original = [call("save_to_library", {"arxiv_id": LORA}, "c0"), call("remove_from_library", {"arxiv_id": ATTN}, "c1")]
    edited = edited_calls(original, [{"id": "c1", "args": {"arxiv_id": REACT}}, {"id": "zzz", "args": {}}, {"id": "c1", "args": {}}, "junk"])
    assert edited == [{"id": "c1", "name": "remove_from_library", "args": {"arxiv_id": REACT}, "type": "tool_call"}]
    assert edited_calls(original, [{"id": "c1", "args": {"arxiv_id": REACT}}, {"id": "c0", "args": "no"}]) is None   # one bad item refuses the whole edit
    assert edited_calls(original, [{"id": "c0", "name": "export_bibliography", "args": {"arxiv_id": LORA}}])[0]["name"] == "save_to_library"
    assert edited_calls(original, []) is None and edited_calls(original, "approve") is None


# ---------------------------------------------------------------- pause, approve, reject, edit
def test_write_pauses_then_approve_runs_it_and_the_run_completes():
    counter = {}
    g = loop_in_parent([SAVE_LORA], counter)
    out = g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    assert "__interrupt__" in out and library() == []                   # paused, nothing written
    request = out["__interrupt__"][0].value
    assert request["actions"] == ["save 2106.09685 (LoRA: Low-Rank Adaptation of Large Language Models) to the library with tags ['peft']"]
    assert pending_approval(g, cfg()) == request and g.get_state(cfg()).next == ("agent",)
    assert counter["agent"] == 1
    out = g.invoke(Command(resume={"action": "approve"}), cfg())
    assert "__interrupt__" not in out and library() == [LORA]
    assert out["messages"][-1].content == "done: 1 results, 0 rejected" and out["analysis"] == "remembered"
    assert counter["agent"] == 2 and g.get_state(cfg()).next == () and pending_approval(g, cfg()) is None
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1 and '"status": "saved"' in tool_msgs[0].content


def test_reject_leaves_the_library_alone_and_tells_the_agent():
    g = loop_in_parent([SAVE_LORA])
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    out = g.invoke(Command(resume={"action": "reject", "reason": "wrong paper"}), cfg())
    assert library() == []
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1 and tool_msgs[0].content.startswith(f"{REJECTED_PREFIX}: wrong paper")
    assert tool_msgs[0].status == "error" and tool_msgs[0].tool_call_id == "c0" and "not done" in tool_msgs[0].content
    assert out["messages"][-1].content == "done: 1 results, 1 rejected"


def test_unknown_decision_is_a_rejection():
    g = loop_in_parent([SAVE_LORA])
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    out = g.invoke(Command(resume="yes please"), cfg())
    assert library() == [] and out["messages"][-1].content.endswith("1 rejected")


def test_edit_replaces_the_arguments_without_a_second_message():
    g = loop_in_parent([SAVE_LORA])
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    out = g.invoke(Command(resume={"action": "edit", "tool_calls": [{"id": "c0", "args": {"arxiv_id": ATTN, "tags": ["attention"]}}]}), cfg())
    assert library() == [ATTN]
    ai_with_calls = [m for m in out["messages"] if getattr(m, "tool_calls", None)]
    assert len(ai_with_calls) == 1 and ai_with_calls[0].tool_calls[0]["args"]["arxiv_id"] == ATTN   # replaced, not appended
    assert out["messages"][-1].content == "done: 1 results, 0 rejected"


def test_invalid_edit_is_a_rejection():
    g = loop_in_parent([SAVE_LORA])
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    out = g.invoke(Command(resume={"action": "edit", "tool_calls": []}), cfg())
    assert library() == [] and out["messages"][-1].content.endswith("1 rejected")


def test_mixed_batch_is_decided_as_a_whole():
    plan = [[call("get_paper", {"arxiv_id": LORA}, "c0"), call("save_to_library", {"arxiv_id": LORA}, "c1")]]
    g = loop_in_parent(plan)
    out = g.invoke({"messages": [HumanMessage("q")]}, cfg("reject"))
    request = out["__interrupt__"][0].value
    assert len(request["tool_calls"]) == 2 and request["actions"][0].startswith("(read-only) get_paper")
    out = g.invoke(Command(resume={"action": "reject", "reason": "no"}), cfg("reject"))
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["c0", "c1"] and library() == []
    assert tool_msgs[0].content.startswith("Not run:") and tool_msgs[1].content.startswith(REJECTED_PREFIX)
    g = loop_in_parent(plan)
    g.invoke({"messages": [HumanMessage("q")]}, cfg("approve"))
    out = g.invoke(Command(resume={"action": "approve"}), cfg("approve"))
    assert library() == [LORA] and sum(1 for m in out["messages"] if isinstance(m, ToolMessage)) == 2


# ---------------------------------------------------------------- the measured mechanics
def test_approval_node_runs_twice_per_pause_and_the_agent_does_not(capfd):
    counter = {}
    g = loop_in_parent([SAVE_LORA], counter)
    g.invoke({"messages": [HumanMessage("q")]}, cfg())
    assert capfd.readouterr().err.count("approval: 1 action(s) awaiting a decision") == 1
    g.invoke(Command(resume={"action": "approve"}), cfg())
    assert capfd.readouterr().err.count("approval: 1 action(s) awaiting a decision") == 1   # printed again on resume
    assert counter["agent"] == 2                                        # before the pause, and after the tools: never re-run


def test_without_the_checkpointer_the_agent_would_run_again_on_resume():
    """Why the loop inherits the main graph's saver (Stages 9-10 compiled it with checkpointer=False):
    the same loop compiled with checkpointer=False still pauses, but the resumed run starts the loop
    over, so the agent is called again before the decision reaches the approval node."""
    counter = {}
    builder = StateGraph(State)
    builder.add_node("agent", scripted_agent([SAVE_LORA], counter))
    builder.add_node("approval", approval, destinations=("tools", "agent"))
    builder.add_node("tools", planning.ToolNode(TOOLS, handle_tool_errors=True))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route_after_agent, {"approval": "approval", "tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    g = parent_with(make_run_agent(builder.compile(checkpointer=False)))
    g.invoke({"messages": [HumanMessage("q")]}, cfg())
    g.invoke(Command(resume={"action": "approve"}), cfg())
    assert counter["agent"] == 3                                        # one extra model call
    assert build_react_graph().checkpointer is None and build_planner_graph().checkpointer is None


def test_new_question_while_pending_abandons_the_request():
    """Why run.py never sends a new message while an approval is pending."""
    counter = {}
    g = loop_in_parent([SAVE_LORA], counter)
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    out = g.invoke({"messages": [HumanMessage("and hello")]}, cfg())
    assert "__interrupt__" in out and counter["agent"] == 2 and library() == []   # asked again, nothing written
    assert [m.content for m in out["messages"] if m.type == "human"] == ["save lora", "and hello"]


def test_resume_without_a_pending_request_starts_a_new_run():
    """Why run.py and the scripts check pending_approval() before sending Command(resume=...)."""
    g = loop_in_parent([SAVE_LORA])
    assert pending_approval(g, cfg()) is None
    out = g.invoke(Command(resume={"action": "approve"}), cfg())
    assert "__interrupt__" in out and library() == []                   # a fresh run that paused, not a resume


def test_budget_counter_restarts_after_an_approval():
    """Measured: a resumed run counts its steps afresh, so one approved write round lets the loop run
    five more rounds (6 in all) where six read rounds alone are stopped. Every extension is gated by a
    human decision, so the budget is bounded by approvals x rounds."""
    read = call("get_paper", {"arxiv_id": LORA})
    g = loop_in_parent([[read]] * 6)
    out = g.invoke({"messages": [HumanMessage("q")]}, cfg("reads"))
    assert out["messages"][-1].content.startswith(STEP_BUDGET_MESSAGE)
    g = loop_in_parent([SAVE_LORA] + [[read]] * 5)
    out = g.invoke({"messages": [HumanMessage("q")]}, cfg("write"))
    out = g.invoke(Command(resume={"action": "approve"}), cfg("write"))
    assert out["messages"][-1].content == "done: 6 results, 0 rejected" and AGENT_LIMIT == 12


def test_pending_approval_survives_a_restart_with_sqlite(tmp_path):
    db = str(tmp_path / "memory.db")
    with SqliteSaver.from_conn_string(db) as saver:
        g1 = loop_in_parent([SAVE_LORA], checkpointer=saver)
        out = g1.invoke({"messages": [HumanMessage("save lora")]}, cfg("restart"))
        assert "__interrupt__" in out
    with SqliteSaver.from_conn_string(db) as saver:                      # a new process: new saver, new graph
        g2 = loop_in_parent([SAVE_LORA], checkpointer=saver)
        request = pending_approval(g2, cfg("restart"))
        assert request and request["tool_calls"][0]["name"] == "save_to_library" and library() == []
        out = g2.invoke(Command(resume={"action": "approve"}), cfg("restart"))
        assert library() == [LORA] and out["messages"][-1].content == "done: 1 results, 0 rejected"
    rows = dict(sqlite3.connect(db).execute("select checkpoint_ns, count(*) from checkpoints group by checkpoint_ns").fetchall())
    assert "" in rows and any(ns.startswith("agent:") for ns in rows)   # the loop checkpoints under its own namespace


def test_experiment_versions_without_a_checkpointer_never_write():
    g = build_version("agent")
    assert g.checkpointer is None
    b = StateGraph(State)
    b.add_node("agent", make_run_agent(build_agent_graph(scripted_agent([SAVE_LORA]))))
    b.add_edge(START, "agent")
    b.add_edge("agent", END)
    out = b.compile().invoke({"messages": [HumanMessage("q")]})            # no checkpointer at all
    assert "__interrupt__" in out and library() == []                   # it pauses and cannot be resumed


# ---------------------------------------------------------------- through the deployed graph
class StubRouter:
    def __init__(self, level, intent):
        self.result = Routing(level=level, intent=intent)

    def invoke(self, messages, config=None):
        return self.result


class StubModel:
    """Stands in for model_with_tools: a scripted agent over the messages it is given."""
    def __init__(self, plan):
        self.node = scripted_agent(plan)

    def invoke(self, messages, config=None):
        return self.node({"messages": messages})["messages"][0]


def test_interrupt_propagates_through_the_deployed_graph(monkeypatch):
    monkeypatch.setattr(nodes, "routing_classifier", StubRouter("complex", "action"))
    monkeypatch.setattr(nodes, "model_with_tools", StubModel([SAVE_LORA]))
    g = build_graph(checkpointer=InMemorySaver())
    out = g.invoke({"messages": [HumanMessage("Save the LoRA paper to my library.")]}, cfg("deployed"))
    assert "__interrupt__" in out and out["intent"] == "action" and out["complexity"] == "complex"
    assert "agent" in g.get_state(cfg("deployed")).next and library() == []
    out = g.invoke(Command(resume={"action": "approve"}), cfg("deployed"))
    assert library() == [LORA] and g.get_state(cfg("deployed")).next == ()
    assert out["messages"][-1].content == "done: 1 results, 0 rejected"
    assert any(snap.next == ("remember",) for snap in g.get_state_history(cfg("deployed")))   # remember ran after the resume


def test_planner_path_pauses_and_resumes(monkeypatch):
    """The Stage 9 executor runs the same loop one level deeper; a write in a step pauses too."""
    monkeypatch.setattr(planning, "planner", lambda state: {"plan": ["save the LoRA paper"]})
    monkeypatch.setattr(planning, "replanner", lambda state: {"plan": [], "messages": [AIMessage("final: " + state["past_steps"][-1][1][:40])]})
    node = make_plan_execute(build_planner_graph(build_react_graph(scripted_agent([SAVE_LORA]))))
    g = parent_with(node)
    out = g.invoke({"messages": [HumanMessage("save lora")]}, cfg("planner"))
    assert "__interrupt__" in out and library() == []
    out = g.invoke(Command(resume={"action": "approve"}), cfg("planner"))
    assert library() == [LORA] and out["messages"][-1].content.startswith("final: done: 1 results")


# ---------------------------------------------------------------- the library tools
def test_library_tools_are_idempotent_and_contained(tmp_path):
    assert tools.save_to_library.invoke({"arxiv_id": f"arXiv:{LORA}v2", "tags": ["PEFT", " peft"]})["status"] == "saved"
    assert tools.save_to_library.invoke({"arxiv_id": LORA})["status"] == "already in library" and library() == [LORA]
    assert "error" in tools.save_to_library.invoke({"arxiv_id": "9999.99999"}) and library() == [LORA]
    assert tools.list_library.invoke({})["entries"][0]["tags"] == ["peft"]
    out = tools.export_bibliography.invoke({"arxiv_ids": [LORA, "../../x", ATTN], "filename": "../../../etc/refs"})
    assert out["status"] == "exported" and out["entries"] == 2 and out["missing"] == ["../../x"]
    written = tools.EXPORT_DIR / "refs.bib"
    assert written.exists() and written.resolve().parent == tools.EXPORT_DIR.resolve()
    assert written.read_text(encoding="utf-8").count("@article{") == 2
    assert tools.format_citation.invoke({"arxiv_id": LORA, "style": "bibtex"})["citation"] in written.read_text(encoding="utf-8")
    assert "error" in tools.export_bibliography.invoke({"arxiv_ids": ["nope"]}) and not (tools.EXPORT_DIR / "references.bib").exists()
    assert tools.remove_from_library.invoke({"arxiv_id": ATTN})["status"] == "not in library"
    assert tools.remove_from_library.invoke({"arxiv_id": LORA})["status"] == "removed" and library() == []


def test_describe_action_covers_every_write_tool():
    assert "ReAct" in tools.describe_action(call("remove_from_library", {"arxiv_id": REACT}))
    line = tools.describe_action(call("export_bibliography", {"arxiv_ids": [REACT, "1234.56789"], "filename": "../x"}))
    assert str(tools.EXPORT_DIR / "x.bib") in line and "2 entries" in line and "not in the catalogue" in line
    assert tools.describe_action(call("search_papers", {"query": "q"})).startswith("(read-only)")


# ---------------------------------------------------------------- the tutorial's test
@pytest.mark.live
def test_write_action_pauses_and_resumes():
    graph = build_graph()
    config = {"configurable": {"thread_id": "hitl"}}
    ctx = Context(user_id="u1")
    out = graph.invoke({"messages": [HumanMessage("Save the LoRA paper to my library.")]}, config, context=ctx)
    assert "__interrupt__" in out
    assert out["__interrupt__"][0].value["tool_calls"][0]["name"] == "save_to_library"
    graph.invoke(Command(resume={"action": "reject", "reason": "test"}), config, context=ctx)
    history = graph.get_state(config).values["messages"]
    assert any(m.type == "tool" and m.content.startswith("Rejected") for m in history)
    assert library() == [] and graph.get_state(config).next == ()


# ---------------------------------------------------------------- after the design review
def test_one_decision_per_turn_a_retry_after_a_rejection_is_not_asked_again(capfd):
    """The prompt says 'do not retry'; the approval node guarantees it: a second write call in the
    same turn is rejected without a pause, so the human is asked at most once per rejected turn."""
    counter = {}
    g = loop_in_parent([SAVE_LORA, [call("save_to_library", {"arxiv_id": LORA}, "c1")]], counter)
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    out = g.invoke(Command(resume={"action": "reject", "reason": "no"}), cfg())
    assert "__interrupt__" not in out and library() == []
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2 and all(m.content.startswith(REJECTED_PREFIX) for m in tool_msgs)
    assert "already rejected in this turn" in tool_msgs[1].content
    assert capfd.readouterr().err.count("awaiting a decision") == 2        # one pause (printed twice), never a second
    assert out["messages"][-1].content == "done: 2 results, 2 rejected"
    # a NEW turn on the same thread asks again: the guard looks back only to the student's last message
    out = g.invoke({"messages": [HumanMessage("save lora, really")]}, cfg())
    assert "__interrupt__" in out


def test_edit_is_validated_against_the_tools_schema():
    original = [call("save_to_library", {"arxiv_id": LORA}, "c0")]
    assert edited_calls(original, [{"id": "c0", "args": {"arxiv_id": ATTN, "tags": ["x"]}}])[0]["args"]["tags"] == ["x"]
    assert edited_calls(original, [{"id": "c0", "args": {"paper": ATTN}}]) is None        # unknown field: refused whole
    assert edited_calls(original, [{"id": "c0", "args": {"arxiv_id": 7}}]) is None         # wrong type
    g = loop_in_parent([SAVE_LORA])
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg())
    out = g.invoke(Command(resume={"action": "edit", "tool_calls": [{"id": "c0", "args": {"arxiv_id": 7}}]}), cfg())
    assert library() == [] and out["messages"][-1].content.endswith("1 rejected")


def test_edited_message_drops_the_providers_copy_of_the_old_arguments():
    msg = AIMessage("", tool_calls=SAVE_LORA, additional_kwargs={"tool_calls": [{"id": "c0", "function": {"arguments": "{...old...}"}}], "refusal": None})
    b = StateGraph(State)
    b.add_node("agent", lambda s: {"messages": [msg]} if not any(isinstance(m, ToolMessage) for m in s["messages"]) else {"messages": [AIMessage("ok")]})
    b.add_node("approval", approval, destinations=("tools", "agent"))
    b.add_node("tools", planning.ToolNode(TOOLS, handle_tool_errors=True))
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", route_after_agent, {"approval": "approval", "tools": "tools", END: END})
    b.add_edge("tools", "agent")
    g = b.compile(checkpointer=InMemorySaver())
    g.invoke({"messages": [HumanMessage("q")]}, cfg())
    out = g.invoke(Command(resume={"action": "edit", "tool_calls": [{"id": "c0", "args": {"arxiv_id": ATTN}}]}), cfg())
    edited = next(m for m in out["messages"] if getattr(m, "tool_calls", None))
    assert "tool_calls" not in edited.additional_kwargs and edited.additional_kwargs.get("refusal", 1) is None
    assert library() == [ATTN]


def test_export_name_refuses_device_names_and_long_names():
    assert tools._export_name("CON.bib") == "references.bib" and tools._export_name("nul") == "references.bib"
    assert tools._export_name("com1.notes") == "references.bib" and tools._export_name("console.bib") == "console.bib"
    assert len(tools._export_name("x" * 300)) == 104 and tools._export_name("refs.BIB") == "refs.bib"


def test_approval_line_states_no_change_overwrite_and_the_real_path():
    assert tools.describe_action(call("remove_from_library", {"arxiv_id": LORA})).endswith("(not in the library: no change)")
    tools.save_to_library.invoke({"arxiv_id": LORA})
    assert tools.describe_action(call("save_to_library", {"arxiv_id": LORA})).endswith("(already in the library: no change)")
    assert "no change" not in tools.describe_action(call("remove_from_library", {"arxiv_id": LORA}))
    line = tools.describe_action(call("export_bibliography", {"arxiv_ids": [LORA], "filename": "refs"}))
    assert str(tools.EXPORT_DIR / "refs.bib") in line and "replaces" not in line
    tools.export_bibliography.invoke({"arxiv_ids": [LORA, ATTN], "filename": "refs"})
    assert "(replaces the existing file, 2 entries)" in tools.describe_action(call("export_bibliography", {"arxiv_ids": [LORA], "filename": "refs"}))


class StubDecisionLLM:
    """Stands in for replanner_llm: re-lists the rejected part as the prompt would without the guard."""
    def __init__(self, step):
        self.step = step
        self.calls = 0

    def invoke(self, messages, config=None):
        self.calls += 1
        return planning.Decision(parts_pending=["the save"], done=False, final_answer="", remaining_steps=[self.step])


def test_planner_path_never_replans_a_rejected_step(monkeypatch):
    """Measured in the design review: without the guard a rejected write was re-planned and the user
    asked again. Now the executor marks the step rejected and the replanner drops any step that
    repeats it, even when its model re-lists the part."""
    step = "Save the LoRA paper (2106.09685) to the library"
    monkeypatch.setattr(planning, "planner", lambda state: {"plan": [step]})
    stub = StubDecisionLLM(step)
    monkeypatch.setattr(planning, "replanner_llm", stub)
    monkeypatch.setattr(planning, "_write_final", lambda request, past: "final from the results")
    node = make_plan_execute(build_planner_graph(build_react_graph(scripted_agent([SAVE_LORA]))))
    g = parent_with(node)
    out = g.invoke({"messages": [HumanMessage("save lora")]}, cfg("planner-reject"))
    assert "__interrupt__" in out
    out = g.invoke(Command(resume={"action": "reject", "reason": "wrong paper"}), cfg("planner-reject"))
    assert "__interrupt__" not in out and library() == [] and stub.calls == 1          # asked once, planned once
    final = out["messages"][-1].content
    assert final.startswith("final from the results") and "rejected by the user, not done: Save the LoRA paper" in final
    assert out.get("past_steps", []) == []                               # plan_execute hands back only the answer (Stage 9)


class StubExtractor:
    def invoke(self, messages, config=None):
        return nodes.Profile(name="Sara", topic="PEFT")


def test_memory_is_written_after_a_resume_only_with_the_context(monkeypatch):
    """Why run.py passes context= on the resume call too: remember runs after the resumed turn, and
    without the runtime context it has no user id and writes nothing."""
    from langgraph.store.memory import InMemoryStore
    from app.nodes import PROFILE_NAMESPACE
    monkeypatch.setattr(nodes, "routing_classifier", StubRouter("complex", "action"))
    monkeypatch.setattr(nodes, "model_with_tools", StubModel([SAVE_LORA]))
    monkeypatch.setattr(nodes, "extractor", StubExtractor())
    store = InMemoryStore()
    g = build_graph(checkpointer=InMemorySaver(), store=store)
    ctx = Context(user_id="u1")
    g.invoke({"messages": [HumanMessage("I am Sara; save the LoRA paper.")]}, cfg("mem-ctx"), context=ctx)
    assert store.get((PROFILE_NAMESPACE, "u1"), "profile") is None      # paused before remember
    g.invoke(Command(resume={"action": "approve"}), cfg("mem-ctx"), context=ctx)
    assert store.get((PROFILE_NAMESPACE, "u1"), "profile").value["name"] == "Sara"
    store2 = InMemoryStore()                                             # a fresh store: nothing is in it unless remember writes
    g2 = build_graph(checkpointer=InMemorySaver(), store=store2)
    g2.invoke({"messages": [HumanMessage("I am Sara; save the LoRA paper.")]}, cfg("mem-noctx"), context=ctx)
    out = g2.invoke(Command(resume={"action": "approve"}), cfg("mem-noctx"))            # resumed WITHOUT the context
    assert store2.get((PROFILE_NAMESPACE, "u1"), "profile") is None and library() == [LORA]   # the extractor's Sara was not written
    # Stage 14: a decision sent without the owner's context is a rejection (another user cannot approve u1's pending
    # write), so the second save did not run: the one LoRA entry is u1's from the first part of this test
    assert [e.get("owner") for e in tools._library_read()] == ["u1"]
    assert any(m.type == "tool" and "different user" in m.content for m in out["messages"])
    assert g2.get_state(cfg("mem-noctx")).next == ()                    # the turn finished; memory silently skipped


def test_the_budget_arithmetic_around_a_pause():
    """Pinned as measured: five read rounds before the write still pause (k=5); six trip the budget
    before the approval node is reached (k=6); after an approval five more read rounds finish (m=5)
    and six trip (m=6); k=5 then m=5 completes 11 tool rounds in one turn, gated by one decision."""
    read = call("get_paper", {"arxiv_id": LORA})
    reads = lambda n: [[read]] * n                        # noqa: E731
    g = loop_in_parent(reads(5) + [SAVE_LORA])
    assert "__interrupt__" in g.invoke({"messages": [HumanMessage("q")]}, cfg("k5"))
    g = loop_in_parent(reads(6) + [SAVE_LORA])
    out = g.invoke({"messages": [HumanMessage("q")]}, cfg("k6"))
    assert "__interrupt__" not in out and out["messages"][-1].content.startswith(STEP_BUDGET_MESSAGE) and library() == []
    g = loop_in_parent([SAVE_LORA] + reads(6))
    g.invoke({"messages": [HumanMessage("q")]}, cfg("m6"))
    out = g.invoke(Command(resume={"action": "approve"}), cfg("m6"))
    assert out["messages"][-1].content.startswith(STEP_BUDGET_MESSAGE) and library() == [LORA]   # the write ran, then the budget
    g = loop_in_parent(reads(5) + [SAVE_LORA] + reads(5))
    g.invoke({"messages": [HumanMessage("q")]}, cfg("k5m5"))
    out = g.invoke(Command(resume={"action": "approve"}), cfg("k5m5"))
    assert out["messages"][-1].content == "done: 11 results, 0 rejected"


def test_a_turn_cut_off_after_the_approved_write_is_finished_not_re_asked():
    """A crash after the write ran (the agent's next call fails) leaves the parent with next=('agent',)
    but no live pause: pending_approval must say None (a stale parent-level interrupt is not re-asked),
    invoke(None) finishes the turn from the loop's own checkpoint, the paper is saved once and the
    thread holds exactly one tool result. The write tools' idempotence is what makes this safe."""
    state = {"failed": False}

    def agent_that_crashes_once(s: State) -> dict:
        turn = []
        for m in reversed(s["messages"]):
            if isinstance(m, HumanMessage):
                break
            turn.append(m)
        if not any(getattr(m, "tool_calls", None) for m in turn):
            return {"messages": [AIMessage("", tool_calls=SAVE_LORA)]}
        if not state["failed"]:
            state["failed"] = True
            raise RuntimeError("simulated crash after the write ran")
        return {"messages": [AIMessage("saved")]}

    g = parent_with(make_run_agent(build_agent_graph(agent_that_crashes_once)))
    g.invoke({"messages": [HumanMessage("save lora")]}, cfg("crash"))
    with pytest.raises(RuntimeError):
        g.invoke(Command(resume={"action": "approve"}), cfg("crash"))
    assert library() == [LORA] and g.get_state(cfg("crash")).next == ("agent",)
    assert pending_approval(g, cfg("crash")) is None                     # no live pause: do not ask again
    out = g.invoke(None, cfg("crash"))                                    # run.py's start-up branch
    assert out["messages"][-1].content == "saved" and library() == [LORA]
    assert sum(1 for m in out["messages"] if isinstance(m, ToolMessage)) == 1 and g.get_state(cfg("crash")).next == ()


def test_older_scripts_survive_an_approval_request(monkeypatch):
    """run_questions.py and hybrid_experiment.py stream the graph; an approval request arrives as an
    '__interrupt__' chunk whose payload is a tuple, not a node update. Both must record it and end the
    run unanswered rather than crash (nobody decides there)."""
    import importlib.util
    from pathlib import Path
    import app.graph as graph_module
    monkeypatch.setattr(nodes, "routing_classifier", StubRouter("complex", "action"))
    monkeypatch.setattr(graph_module, "build_agent_graph", lambda node=None: build_agent_graph(scripted_agent([SAVE_LORA])))
    root = Path(__file__).resolve().parents[1]
    scripts = {}
    for name in ("run_questions", "hybrid_experiment"):
        spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
        scripts[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scripts[name])
    row = scripts["run_questions"].run_one(build_graph(), "Save the LoRA paper to my library.")
    assert row["approvals"] == 1 and not row["answer"] and library() == []
    row = scripts["hybrid_experiment"].run_one(build_version("agent"), "Save the LoRA paper to my library.")   # as the harness uses it
    assert row["approval_requested"] and row["answer"] is None and row["error"] is None and library() == []


def test_planner_path_asks_once_even_for_a_second_action_step_worded_differently(monkeypatch):
    """Review finding: each executor step runs the loop on fresh messages, so the approval node could
    not see an earlier step's rejection and a second action step phrased without the regex's verbs
    ("Put the ReAct paper into the library") asked the human again. The executor now carries the
    rejection in the state and the approval node refuses the write without asking."""
    first, second = "Save the LoRA paper (2106.09685) to the library", "Put the ReAct paper (2210.03629) into the library"
    monkeypatch.setattr(planning, "planner", lambda state: {"plan": [first, second]})
    stub = StubDecisionLLM(second)
    monkeypatch.setattr(planning, "replanner_llm", stub)
    monkeypatch.setattr(planning, "_write_final", lambda request, past: "final from the results")
    assert not planning.ACTION_STEP.search(second)                       # the lexical guard alone would miss it
    react = scripted_agent([SAVE_LORA, [call("save_to_library", {"arxiv_id": "2210.03629"}, "c9")]])
    node = make_plan_execute(build_planner_graph(build_react_graph(react)))
    g = parent_with(node)
    out = g.invoke({"messages": [HumanMessage("save lora and react")]}, cfg("planner-twice"))
    assert "__interrupt__" in out
    out = g.invoke(Command(resume={"action": "reject", "reason": "not now"}), cfg("planner-twice"))
    assert "__interrupt__" not in out and library() == []               # asked once; the second write was refused in code
    final = out["messages"][-1].content
    assert "rejected by the user, not done: Save the LoRA paper" in final


def test_a_call_with_invalid_arguments_is_returned_to_the_agent_without_asking(capfd):
    """Review finding: the human was shown 'save ... with tags [\'peft\']' for a call whose tags were a
    string, approved it, and the tool failed. Now the batch goes back to the model with an error."""
    bad = call("save_to_library", {"arxiv_id": LORA, "tags": "peft"}, "c0")
    g = loop_in_parent([[bad], SAVE_LORA])                               # the model corrects itself on the second round
    out = g.invoke({"messages": [HumanMessage("save lora")]}, cfg("invalid-call"))
    assert "__interrupt__" in out and library() == []                   # only the corrected call is asked
    assert out["__interrupt__"][0].value["tool_calls"][0]["args"]["tags"] == ["peft"]
    assert "approval: a call with invalid arguments" in capfd.readouterr().err
    out = g.invoke(Command(resume={"action": "approve"}), cfg("invalid-call"))
    errors = [m for m in out["messages"] if isinstance(m, ToolMessage) and _text(m.content).startswith("Not run: the batch held a call with invalid arguments")]
    assert errors and errors[0].status == "error" and errors[0].tool_call_id == "c0" and library() == [LORA]


def test_a_write_dropped_from_an_edited_batch_counts_as_this_turns_decision():
    """Review finding: an edit that kept the read and dropped the write left no trace, so the model
    re-proposed the write and the human was asked again in the same turn."""
    read = call("get_paper", {"arxiv_id": LORA}, "r0")
    g = loop_in_parent([[read, *SAVE_LORA], SAVE_LORA])                  # round 1 mixed batch; round 2 re-proposes the save
    out = g.invoke({"messages": [HumanMessage("look up and save lora")]}, cfg("edit-drop"))
    assert "__interrupt__" in out
    out = g.invoke(Command(resume={"action": "edit", "tool_calls": [{"id": "r0", "args": {"arxiv_id": LORA}}]}), cfg("edit-drop"))
    assert "__interrupt__" not in out and library() == []               # not asked again; the re-proposed save was refused
    msgs = g.get_state(cfg("edit-drop")).values["messages"]
    assert any(isinstance(m, AIMessage) and m.additional_kwargs.get("dropped_calls") == ["save_to_library"] for m in msgs)
    assert any(isinstance(m, ToolMessage) and "dropped save_to_library from the edited batch" in _text(m.content) for m in msgs)


def test_resumed_turn_keeps_its_trace_when_the_window_setting_changed(monkeypatch, tmp_path):
    """Review finding: the agent wrapper sliced the loop's messages by a recomputed window length; a
    MAX_HISTORY_MESSAGES change between the pause and the resume dropped the tool trace or the answer."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    import sqlite3
    conn = sqlite3.connect(str(tmp_path / "w.db"), check_same_thread=False)
    try:
        g = loop_in_parent([SAVE_LORA], checkpointer=SqliteSaver(conn))
        filler = [HumanMessage(f"q{i}") if i % 2 == 0 else AIMessage(f"a{i}") for i in range(24)]
        monkeypatch.setenv("MAX_HISTORY_MESSAGES", "20")
        out = g.invoke({"messages": filler + [HumanMessage("save lora")]}, cfg("window"))
        assert "__interrupt__" in out
        monkeypatch.setenv("MAX_HISTORY_MESSAGES", "0")                  # a restart with trimming off
        out = g.invoke(Command(resume={"action": "approve"}), cfg("window"))
        msgs = out["messages"]
        assert isinstance(msgs[-1], AIMessage) and not msgs[-1].tool_calls   # the answer, not the question
        assert any(isinstance(m, ToolMessage) and m.name == "save_to_library" for m in msgs[-4:])   # the trace is in the thread
        assert len(msgs) == 24 + 1 + 3 and library() == [LORA]
    finally:
        conn.close()


def test_damaged_or_unreadable_library_file_is_reported_and_never_rewritten(tmp_path):
    """Review finding: a library file re-saved as ANSI raised UnicodeDecodeError inside the approval
    node, and a BOM made the first entry vanish on the next save. Now the problem is reported, the
    approval line warns, the write tools refuse to rewrite, and a BOM is read through."""
    good = json.dumps({"arxiv_id": ATTN, "title": "Attention Is All You Need", "year": 2017, "tags": []})
    tools.LIBRARY_PATH.write_bytes(b"\xef\xbb\xbf" + good.encode("utf-8") + b"\n")   # a BOM in front of a sound entry
    assert library() == [ATTN] and "warning" not in tools.list_library.invoke({})
    assert tools.save_to_library.invoke({"arxiv_id": LORA})["status"] == "saved" and library() == [ATTN, LORA]
    tools.LIBRARY_PATH.write_text(good + "\n{not json\n", encoding="utf-8")          # a damaged line
    listed = tools.list_library.invoke({})
    assert listed["count"] == 1 and "damaged" in listed["warning"]
    assert "damaged" in tools.save_to_library.invoke({"arxiv_id": LORA})["error"]
    assert "damaged" in tools.remove_from_library.invoke({"arxiv_id": ATTN})["error"]
    assert tools.LIBRARY_PATH.read_text(encoding="utf-8") == good + "\n{not json\n"   # untouched
    assert "WARNING: library file damaged" in tools.describe_action(call("save_to_library", {"arxiv_id": LORA}))
    tools.LIBRARY_PATH.write_bytes(json.dumps({"arxiv_id": ATTN, "title": "Schr\u00f6dinger"}, ensure_ascii=False).encode("cp1252") + b"\n")   # not UTF-8
    assert "unreadable" in tools.list_library.invoke({})["warning"]
    assert "unreadable" in tools.save_to_library.invoke({"arxiv_id": LORA})["error"]
    assert "WARNING: library file unreadable" in tools.describe_action(call("remove_from_library", {"arxiv_id": ATTN}))


def test_library_writes_are_exclusive_across_processes():
    """Review finding: the lock was per process, so two sessions saving at once lost an entry. The
    read-modify-write now holds an OS lock on a sidecar file: a second process waits, then succeeds;
    with a short timeout it returns an error instead of writing."""
    import subprocess, sys, time
    from pathlib import Path
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); from app import tools; "
            "print(json.dumps(tools.save_to_library.invoke({'arxiv_id': sys.argv[2]})))")
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "LIBRARY_PATH": str(tools.LIBRARY_PATH), "ARXIV_LIVE": "0", "S2_LIVE": "0"}
    with tools._library_lock():                                          # this process holds the lock
        t0 = time.perf_counter()
        waiting = subprocess.Popen([sys.executable, "-c", code, root, LORA], env={**env, "LIBRARY_LOCK_TIMEOUT": "20"},
                                   stdout=subprocess.PIPE, text=True)
        refused = subprocess.run([sys.executable, "-c", code, root, ATTN], env={**env, "LIBRARY_LOCK_TIMEOUT": "0.3"},
                                 capture_output=True, text=True, timeout=60)
        assert "being written by another session" in json.loads(refused.stdout)["error"]
        time.sleep(0.5)
        assert waiting.poll() is None                                    # still waiting for the lock
    out, _ = waiting.communicate(timeout=60)
    assert json.loads(out)["status"] == "saved" and time.perf_counter() - t0 >= 0.5 and library() == [LORA]


def test_harness_records_no_undelivered_decision_when_capped(monkeypatch):
    """Review finding: on the (max_resumes + 1)-th pass the harness appended a request and a decision
    that were never sent."""
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("approval_experiment", root / "scripts" / "approval_experiment.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)

    class Stuck:                                                         # a graph that pauses on every pass
        checkpointer = object()
        def stream(self, *a, **k):
            return iter(())
    monkeypatch.setattr(harness, "pending_approval", lambda graph, cfg: {"actions": ["x"], "tool_calls": []})
    row = harness.run_one(Stuck(), "save", "approve", max_resumes=2)
    assert row["error"] == "still pending after 2 resumes (capped)"
    assert len(row["approvals"]) == 2 and len(row["decisions"]) == 2    # only what was actually sent


def test_invoke_scripts_record_a_paused_turn_as_unanswered(monkeypatch):
    """Review finding: memory_experiment and profile_experiment read messages[-1] as the answer; on a
    pause that is the student's own question."""
    import importlib.util
    from pathlib import Path
    import app.graph as graph_module
    monkeypatch.setattr(nodes, "routing_classifier", StubRouter("complex", "action"))
    monkeypatch.setattr(graph_module, "build_agent_graph", lambda node=None: build_agent_graph(scripted_agent([SAVE_LORA])))
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("memory_experiment", root / "scripts" / "memory_experiment.py")
    mem = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mem)
    row = mem.run_turn(build_graph(checkpointer=InMemorySaver()), "Save the LoRA paper to my library.", "mem-pause")
    assert row["answer"] is None and row["error"] == "approval requested; not answered here" and library() == []
