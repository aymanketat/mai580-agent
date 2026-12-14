"""Stage 12: tracing and run logs.

1 live test = the tutorial's test_trace_written (its question adapted to use case B). The rest run
offline with stub graphs: emit() outside a run, events from a tool inside a wrapped subgraph, the
record's nodes / tool calls / tool runs, model-call attribution to the node that made it (fake chat
model, and the callback handler directly), tool errors, the five statuses, a pause and its resume
as two runs, key-shaped strings masked in the log, a graph without a checkpointer, the project's
step budget as the default, the deployed graph with the Stage 10/11 stubs, the summary numbers and
the eval/summary.py command. The last section pins the fixes of the Stage 12 code review: a resume
records the pre-pause tool call once, the node that raised is named from the checkpoint, Ctrl-C is
logged, cached input is priced at the cached price and an unknown model gets no price, the summary
survives runs without nodes and lists loop budget stops, ordinary words are not masked, repeated or
missing tool-call ids, content blocks as the answer, the first interrupt kept, percentiles at n=30,
and the experiment script's --only check and repository-relative paths."""
import importlib.util
import json
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

import app.nodes as nodes
from app.graph import RECURSION_LIMIT, build_graph, make_run_agent
from app.monitor import (PRICE_PER_1M, TraceCallbacks, cost_usd, emit, format_summary, price_model, read_traces, redact,
                         run_traced, summarise)
from app.nodes import Routing
from app.state import Context


class S(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str


def usage(i, o):
    return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}


@tool
def ping(x: int) -> dict:
    """Echo x (emits a custom event)."""
    emit({"event": "ping", "x": x})
    return {"pong": x}


@tool
def broken(x: int) -> dict:
    """Always reports a failure the project's way."""
    return {"error": "rate_limited", "detail": "try later"}


@tool
def raises(x: int) -> dict:
    """Always raises."""
    raise RuntimeError("boom")


def loop_graph(tools, first_call):
    """A two-round agent: one tool call, then the answer. Compiled as the inner loop."""
    rounds = {"n": 0}

    def agent(state):
        rounds["n"] += 1
        if rounds["n"] == 1:
            return {"messages": [AIMessage("", tool_calls=[first_call], usage_metadata=usage(10, 2))]}
        return {"messages": [AIMessage("done", usage_metadata=usage(20, 3))]}

    def route(state):
        return "tools" if state["messages"][-1].tool_calls else END

    return (StateGraph(S).add_node("agent", agent).add_node("tools", ToolNode(tools, handle_tool_errors=True))
            .add_edge(START, "agent").add_conditional_edges("agent", route).add_edge("tools", "agent").compile())


def hybrid_like(inner, checkpointer=None):
    """classify -> agent (the inner loop run inside a wrapper node with the parent's config, as
    app.graph.make_run_agent does) -> END."""
    def wrapper(state, config=None):
        last = None
        for last in inner.stream({"messages": state["messages"]}, config, stream_mode="values"):
            pass
        return {"messages": last["messages"][len(state["messages"]):]}

    def classify(state):
        emit({"event": "classified", "level": "complex"})
        return {"intent": "paper_lookup"}

    b = StateGraph(S).add_node("classify", classify).add_node("agent", wrapper)
    b.add_edge(START, "classify").add_edge("classify", "agent").add_edge("agent", END)
    return b.compile(checkpointer=checkpointer)


def cfg(thread="t"):
    return {"configurable": {"thread_id": thread}}


def ask(graph, text, log, **kw):
    return run_traced(graph, {"messages": [HumanMessage(text)]}, kw.pop("config", cfg()), log=log, **kw)


# ---------------------------------------------------------------- emit and the record
def test_emit_outside_a_run_is_a_noop():
    assert emit({"event": "nothing"}) is False


def test_record_holds_nodes_events_tool_calls_and_tool_runs_and_is_one_json_line(tmp_path):
    call = {"name": "ping", "args": {"x": 1}, "id": "c1"}
    g = hybrid_like(loop_graph([ping], call), InMemorySaver())
    log = tmp_path / "t.jsonl"
    run = ask(g, "hi", log)
    assert run["status"] == "ok" and run["error"] is None and run["interrupt"] is None
    assert [n["node"] for n in run["nodes"]] == ["classify", "agent/agent", "agent/tools", "agent/agent", "agent"]
    assert all(n["dt_s"] >= 0 and n["end_s"] >= n["dt_s"] for n in run["nodes"])
    assert [e["event"] for e in run["events"]] == ["classified", "ping"]      # from a node and from a tool inside the loop
    assert run["events"][1]["x"] == 1 and run["events"][1]["t"] >= run["events"][0]["t"]
    assert run["tool_calls"] == [{"name": "ping", "args": {"x": 1}, "node": "agent/agent"}]   # once, not again from the wrapper
    assert [(t["name"], t["node"], t["status"]) for t in run["tool_runs"]] == [("ping", "agent/tools", "ok")]
    assert run["answer"] == "done" and run["route"] == {"intent": "paper_lookup", "complexity": None, "architecture": "agent"}
    assert run["kind"] == "request" and run["input"] == "hi" and run["thread_id"] == "t" and run["user_id"] is None
    assert run["latency_s"] > 0 and run["node_stats"]["agent/tools"]["tool_runs"] == 1
    rows = read_traces(log)
    assert len(rows) == 1 and rows[0]["run_id"] == run["run_id"] and rows[0]["status"] == "ok"
    assert set(rows[0]) >= {"run_id", "started", "nodes", "tool_calls", "events", "tokens_in", "tokens_out",
                            "latency_s", "cost_usd", "route", "answer", "status", "llm_calls", "tool_runs", "node_stats"}
    assert "profile" not in rows[0] and "messages" not in rows[0]          # the log is a record, not the state


def test_model_calls_are_attributed_to_the_node_that_made_them(tmp_path):
    fake = GenericFakeChatModel(messages=iter([AIMessage("done", usage_metadata=usage(11, 2))]))

    def agent(state):
        return {"messages": [fake.invoke(state["messages"])]}
    inner = StateGraph(S).add_node("agent", agent).add_edge(START, "agent").add_edge("agent", END).compile()
    run = ask(hybrid_like(inner), "hi", tmp_path / "t.jsonl", config={})
    assert [(c["node"], c["tokens_in"], c["tokens_out"]) for c in run["llm_calls"]] == [("agent/agent", 11, 2)]
    assert run["tokens_in"] == 11 and run["tokens_out"] == 2 and run["cost_usd"] == cost_usd(11, 2)
    assert run["cost_usd"] == round((11 * PRICE_PER_1M["input"] + 2 * PRICE_PER_1M["output"]) / 1e6, 6)
    assert run["node_stats"]["agent/agent"]["llm_calls"] == 1 and run["node_stats"]["agent/agent"]["tokens_in"] == 11
    assert run["node_stats"]["agent"]["llm_calls"] == 0                   # the wrapper made no call of its own


def test_callbacks_read_usage_from_the_message_or_the_llm_output_and_record_errors():
    cb = TraceCallbacks()
    rid = uuid.uuid4()
    cb.on_chat_model_start({}, [[]], run_id=rid, metadata={"langgraph_node": "classify_complexity",
                                                          "langgraph_checkpoint_ns": "classify_complexity:1"})
    cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage("", usage_metadata=usage(5, 1)))]]), run_id=rid)
    rid2 = uuid.uuid4()
    cb.on_chat_model_start({}, [[]], run_id=rid2, metadata={"langgraph_node": "agent",
                                                           "langgraph_checkpoint_ns": "agent:a|agent:b"})
    cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage("x"))]],
                            llm_output={"token_usage": {"prompt_tokens": 7, "completion_tokens": 3}}), run_id=rid2)
    rid3 = uuid.uuid4()
    cb.on_chat_model_start({}, [[]], run_id=rid3, metadata={"langgraph_node": "remember"})
    cb.on_llm_error(RuntimeError("refused"), run_id=rid3)
    assert [(c["node"], c["tokens_in"], c["tokens_out"]) for c in cb.llm_calls] == \
        [("classify_complexity", 5, 1), ("agent/agent", 7, 3), ("remember", 0, 0)]
    assert cb.llm_calls[2]["error"].startswith("RuntimeError: refused") and all(c["latency_s"] >= 0 for c in cb.llm_calls)
    assert cb._open == {}


def test_tool_failures_are_tool_errors_in_the_record(tmp_path):
    for t, status in ((broken, "error"), (raises, "raised")):   # returned vs raised
        call = {"name": t.name, "args": {"x": 1}, "id": "c1"}
        run = ask(hybrid_like(loop_graph([t], call)), "hi", tmp_path / "t.jsonl", config={})
        assert run["status"] == "ok"                                  # the loop handled it; the run completed
        assert [(r["name"], r["status"]) for r in run["tool_runs"]] == [(t.name, status)]
        assert run["tool_runs"][0]["error"]


# ---------------------------------------------------------------- statuses
def test_budget_stop_is_recorded_not_raised(tmp_path):
    def forever(state):
        return {"messages": [AIMessage("again")]}
    g = StateGraph(S).add_node("loop", forever).add_edge(START, "loop").add_edge("loop", "loop").compile()
    run = ask(g, "go", tmp_path / "t.jsonl", config={"recursion_limit": 3})
    assert run["status"] == "budget" and "GraphRecursionError" in run["error"] and len(run["nodes"]) == 3
    assert read_traces(tmp_path / "t.jsonl")[0]["status"] == "budget"


def test_node_error_is_recorded_not_raised(tmp_path):
    def bad(state):
        raise ValueError("no catalogue")
    g = StateGraph(S).add_node("bad", bad).add_edge(START, "bad").add_edge("bad", END).compile()
    run = ask(g, "go", tmp_path / "t.jsonl", config={})
    assert run["status"] == "error" and run["error"] == "ValueError: no catalogue" and run["answer"] is None
    assert run["failed_node"] is None                      # no checkpointer: the node that raised cannot be read back
    assert read_traces(tmp_path / "t.jsonl")[0]["error"] == "ValueError: no catalogue"
    assert "failed node: not in the record; last finished node None" in format_summary(summarise(read_traces(tmp_path / "t.jsonl")))


def test_a_pause_and_its_resume_are_two_runs(tmp_path):
    request = {"question": "Approve these actions?", "actions": ["save 2106.09685"],
               "tool_calls": [{"name": "save_to_library", "args": {"arxiv_id": "2106.09685"}, "id": "c1"}]}

    def gate(state):
        emit({"event": "approval_requested", "writes": 1, "actions": request["actions"]})
        decision = interrupt(request)
        emit({"event": "approval_decided", "action": decision.get("action")})
        return {"messages": [AIMessage(f"done: {decision.get('action')}")]}
    g = StateGraph(S).add_node("gate", gate).add_edge(START, "gate").add_edge("gate", END).compile(checkpointer=InMemorySaver())
    log = tmp_path / "t.jsonl"
    first = ask(g, "save it", log)
    assert first["status"] == "interrupted" and first["interrupt"] == request and first["answer"] is None
    assert [e["event"] for e in first["events"]] == ["approval_requested"]
    second = run_traced(g, Command(resume={"action": "reject", "reason": "wrong paper"}), cfg(), log=log)
    assert second["kind"] == "resume" and second["input"] == "reject: wrong paper"
    assert second["status"] == "ok" and second["answer"] == "done: reject"
    assert [e["event"] for e in second["events"]] == ["approval_requested", "approval_decided"]   # the node re-runs on resume
    rows = read_traces(log)
    assert len(rows) == 2 and rows[0]["interrupt"] == {"actions": ["save 2106.09685"]}   # the log keeps what the human saw
    assert rows[0]["thread_id"] == rows[1]["thread_id"] == "t"
    third = run_traced(g, Command(resume="approve"), cfg(), log=log)   # a bare resume value, nothing pending: no node runs
    assert third["input"] == "approve" and third["status"] == "ok" and third["nodes"] == []
    # the continue path run.py uses for a cut-off turn: an unanswered pause, continued with None, is asked again
    fresh = run_traced(g, {"messages": [HumanMessage("save it again")]}, cfg("t2"), log=log)
    assert fresh["status"] == "interrupted"
    cont = run_traced(g, None, cfg("t2"), log=log)
    assert cont["kind"] == "continue" and cont["status"] == "interrupted" and cont["interrupt"] == request
    assert [e["event"] for e in cont["events"]] == ["approval_requested"]


# ---------------------------------------------------------------- what is never written
def test_key_shaped_strings_are_masked_in_the_log(tmp_path):
    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"
    call = {"name": "ping", "args": {"x": 1, "note": secret}, "id": "c1"}
    g = hybrid_like(loop_graph([ping], call))
    log = tmp_path / "t.jsonl"
    run = run_traced(g, {"messages": [HumanMessage(f"my key is {secret}")]}, {}, log=log)
    assert run["status"] == "ok"
    text = log.read_text(encoding="utf-8")
    assert secret not in text and "sk-[redacted]" in text
    assert redact("token lsv2_pt_0123456789abcdefghijkl ok") == "token lsv2_pt-[redacted] ok"
    assert redact("arXiv:2106.09685 and ghp-short") == "arXiv:2106.09685 and ghp-short"   # too short to be a key
    assert redact("the skateboarding12 trick, task-management, risky_business") == "the skateboarding12 trick, task-management, risky_business"
    assert redact("AKIAABCDEFGHIJKLMNOP x") == "AKIA-[redacted] x" and redact("github_pat_abcdefghijklmnop12") == "github_pat-[redacted]"


def test_recursion_limit_defaults_to_the_projects(tmp_path):
    seen = {}

    def node(state, config):
        seen["limit"] = config["recursion_limit"]
        return {"messages": [AIMessage("ok")]}
    g = StateGraph(S).add_node("n", node).add_edge(START, "n").add_edge("n", END).compile()
    ask(g, "x", tmp_path / "t.jsonl", config={})
    assert seen["limit"] == RECURSION_LIMIT
    ask(g, "x", tmp_path / "t.jsonl", config={"recursion_limit": 5})
    assert seen["limit"] == 5


# ---------------------------------------------------------------- the deployed graph, offline
class StubRouter:
    def __init__(self, level, intent):
        self.result = Routing(level=level, intent=intent)

    def invoke(self, messages, config=None):
        return self.result


def test_deployed_graph_trace_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(nodes, "routing_classifier", StubRouter("simple", "other"))
    fake = GenericFakeChatModel(messages=iter([AIMessage("Hello! I can help with papers.", usage_metadata=usage(30, 8))]))
    monkeypatch.setattr(nodes, "model", fake)
    g = build_graph()                                                 # anonymous: no profile call
    run = ask(g, "Hi!", tmp_path / "t.jsonl", config=cfg("d"))
    assert run["status"] == "ok"
    assert [n["node"] for n in run["nodes"]] == ["input_guard", "load_profile", "classify_complexity", "direct_answer/direct_answer",   # Stage 14:
                                                 "direct_answer", "remember", "output_guard"]               # the guards (judge off: no model call)
    assert run["route"] == {"intent": "other", "complexity": "simple", "architecture": "direct_answer"}
    assert run["answer"] == "Hello! I can help with papers." and run["tokens_in"] == 30
    assert run["llm_calls"][0]["node"] == "direct_answer/direct_answer"


# ---------------------------------------------------------------- the summary
def rows_for_summary():
    def row(i, latency, cost, status="ok", route="agent", tools=(), nodes=(), tokens=(100, 10), error=None, events=()):
        return {"run_id": f"r{i}", "input": f"request {i}", "latency_s": latency, "cost_usd": cost, "status": status,
                "route": {"intent": "paper_lookup", "complexity": "complex", "architecture": route},
                "tool_calls": [{"name": t, "args": {}, "node": "agent/agent"} for t in tools],
                "nodes": [{"node": n, "end_s": 0, "dt_s": dt} for n, dt in nodes],
                "tokens_in": tokens[0], "tokens_out": tokens[1], "llm_calls": [{}] * 2, "error": error,
                "tool_runs": [], "events": list(events)}
    return [
        row(1, 1.0, 0.001, tools=("get_paper",), nodes=(("classify_complexity", 0.5), ("agent/agent", 0.5))),
        row(2, 2.0, 0.002, tools=("get_paper", "search_papers"), nodes=(("classify_complexity", 0.5), ("agent/tools", 1.5))),
        row(3, 3.0, 0.003, route="workflow", tools=(), nodes=(("classify_complexity", 0.5), ("workflow/retrieve", 2.5))),
        row(4, 4.0, 0.004, tools=("get_paper", "get_citation_count"), nodes=(("classify_complexity", 1.0), ("agent/agent", 3.0))),
        row(5, 10.0, 0.020, status="budget", tools=("search_papers",) * 3, tokens=(5000, 300), error="GraphRecursionError",
            nodes=(("classify_complexity", 0.5), ("agent/agent", 9.5)), events=({"t": 9.9, "event": "budget_exhausted", "node": "agent"},)),
    ]


def test_summary_finds_the_numbers_the_tutorial_and_the_experiment_ask_for():
    s = summarise(rows_for_summary())
    assert s["runs"] == 5 and s["errors"] == 1 and s["error_rate"] == 0.2 and s["status_counts"] == {"ok": 4, "budget": 1}
    assert s["runs_with_tool_errors"] == 0
    paused = summarise(rows_for_summary() + [{"run_id": "r6", "status": "interrupted", "latency_s": 1, "cost_usd": 0, "nodes": [],
                                              "tool_runs": [{"name": "x", "status": "error"}], "events": []}])
    assert paused["runs"] == 6 and paused["errors"] == 1 and paused["status_counts"]["interrupted"] == 1   # a pause is not a failure
    assert paused["runs_with_tool_errors"] == 1 and paused["tool_failures"][0]["run_id"] == "r6"
    assert "runs with a tool error (the run completed): 1" in format_summary(paused) and "tool x (error)" in format_summary(paused)
    assert s["latency_p50_s"] == 3.0 and s["latency_p95_s"] == 10.0
    assert s["cost_mean_usd"] == 0.006 and s["cost_total_usd"] == 0.03
    assert s["top_tools"][0] == ("search_papers", 4) and s["top_tools"][1] == ("get_paper", 3) and s["top_tools"][2] == ("get_citation_count", 1)
    assert s["routes"] == {"agent": 4, "workflow": 1} and s["intents"] == {"paper_lookup": 5}
    assert s["slowest_node_single"]["node"] == "agent/agent" and s["slowest_node_single"]["max_s"] == 9.5 \
        and s["slowest_node_single"]["max_run"] == "r5"
    assert s["slowest_node_total"]["node"] == "agent/agent" and s["slowest_node_total"]["time_s"] == 13.0
    assert s["nodes"]["classify_complexity"] == {"runs": 5, "time_s": 3.0, "max_s": 1.0, "max_run": "r4", "mean_s": 0.6}
    assert s["most_expensive"]["run_id"] == "r5" and s["most_expensive"]["tool_calls"] == ["search_papers"] * 3
    assert [f["run_id"] for f in s["failures"]] == ["r5"]
    f = s["failures"][0]
    assert f["status"] == "budget" and f["last_node"] == "agent/agent" and f["error"] == "GraphRecursionError"
    assert f["events"][0]["event"] == "budget_exhausted"
    text = format_summary(s)
    assert s["runs_with_budget_stop"] == 1 and s["budget_stops"][0]["run_id"] == "r5"   # r5's loop stopped on its budget
    for needle in ("runs: 5", "error rate 20.0%", "runs with a tool error: 0", "runs stopped by the loop budget: 1", "p50 3.00s", "p95 10.00s", "search_papers x4", "agent 4, workflow 1",
                   "slowest node (single execution): agent/agent 9.50s in run r5", "most expensive request: $0.02000",
                   "failures: 1", "[budget] run r5 route", "failed node: not in the record; last finished node agent/agent"):
        assert needle in text, needle
    assert summarise([]) == {"runs": 0} and format_summary({"runs": 0}) == "no runs in the log"


def test_summary_percentiles_and_damaged_lines(tmp_path):
    assert summarise([{"latency_s": 2.0, "cost_usd": 0, "status": "ok"}])["latency_p95_s"] == 2.0
    log = tmp_path / "t.jsonl"
    log.write_text(json.dumps({"run_id": "a", "latency_s": 1, "cost_usd": 0.001, "status": "ok"}) + "\nnot json\n", encoding="utf-8")
    rows = read_traces(log)
    assert len(rows) == 2 and rows[1] == {"_damaged": True} and summarise(rows)["runs"] == 1


def test_summary_command(tmp_path, capsys):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("summary_cli", Path(__file__).resolve().parent.parent / "eval" / "summary.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    log = tmp_path / "t.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in rows_for_summary()) + "\nbroken\n", encoding="utf-8")
    assert cli.main([str(log)]) == 0
    out = capsys.readouterr().out
    assert "skipped 1 damaged line(s)" in out and "runs: 5" in out and "most expensive request" in out
    assert cli.main([str(log), "--json"]) == 0 and json.loads(capsys.readouterr().out)["runs"] == 5
    log.write_text(log.read_text(encoding="utf-8") + json.dumps({**rows_for_summary()[0], "run_id": "x", "label": "probe"}) + "\n", encoding="utf-8")
    assert cli.main([str(log), "--label", "probe", "--json"]) == 0 and json.loads(capsys.readouterr().out)["runs"] == 1
    assert cli.main([str(tmp_path / "missing.jsonl")]) == 1


# ---------------------------------------------------------------- the fixes of the Stage 12 code review
class PS(TypedDict):
    messages: Annotated[list, add_messages]
    profile: dict


def approval_loop(tools, first_call):
    """The Stage 11 shape: agent -> approval (interrupt) -> tools -> agent, compiled as the inner loop."""
    rounds = {"n": 0}

    def agent(state):
        rounds["n"] += 1
        if rounds["n"] == 1:
            return {"messages": [AIMessage("", tool_calls=[first_call])]}
        return {"messages": [AIMessage("done")]}

    def approval(state):
        interrupt({"question": "ok?", "actions": [first_call["name"]], "tool_calls": state["messages"][-1].tool_calls})
        return Command(goto="tools")

    def route(state):
        return "approval" if state["messages"][-1].tool_calls else END

    return (StateGraph(PS).add_node("agent", agent).add_node("approval", approval, destinations=("tools",))
            .add_node("tools", ToolNode(tools)).add_edge(START, "agent").add_conditional_edges("agent", route)
            .add_edge("tools", "agent").compile())


def deployed_like(inner):
    """classify -> agent (the real app.graph.make_run_agent wrapper) -> END, with a checkpointer."""
    return (StateGraph(PS).add_node("classify", lambda s: {"profile": {}}).add_node("agent", make_run_agent(inner))
            .add_edge(START, "classify").add_edge("classify", "agent").add_edge("agent", END).compile(checkpointer=InMemorySaver()))


def test_a_resume_records_the_pre_pause_tool_call_once_and_a_pause_knows_its_route(tmp_path):
    call = {"name": "ping", "args": {"x": 1}, "id": "call_1"}
    g = deployed_like(approval_loop([ping], call))
    log = tmp_path / "t.jsonl"
    first = ask(g, "save it", log)
    assert first["status"] == "interrupted" and [(c["name"], c["node"]) for c in first["tool_calls"]] == [("ping", "agent/agent")]
    assert first["route"]["architecture"] == "agent"                 # known although the run paused inside the wrapper
    second = run_traced(g, Command(resume={"action": "approve"}), cfg(), log=log)
    assert second["status"] == "ok" and second["answer"] == "done" and second["route"]["architecture"] == "agent"
    assert second["tool_calls"] == []                                # the wrapper re-sends the pre-pause message: not counted again
    assert [(t["name"], t["node"]) for t in second["tool_runs"]] == [("ping", "agent/tools")]
    assert summarise(read_traces(log))["top_tools"] == [("ping", 1)]   # one tool execution, counted once over the two lines


def test_the_node_that_raised_is_named_from_the_checkpoint(tmp_path):
    def agent(state):
        raise RuntimeError("API down")
    inner = StateGraph(PS).add_node("agent", agent).add_edge(START, "agent").add_edge("agent", END).compile()
    log = tmp_path / "t.jsonl"
    run = ask(deployed_like(inner), "go", log)
    assert run["status"] == "error" and run["error"] == "RuntimeError: API down"
    assert run["failed_node"] == "agent/agent" and run["next"] == ["agent"]
    assert [n["node"] for n in run["nodes"]] == ["classify"] and run["route"]["architecture"] == "agent"

    def bad(state):
        raise ValueError("store down")
    g2 = (StateGraph(S).add_node("first", lambda s: {"intent": "x"}).add_node("bad", bad)
          .add_edge(START, "first").add_edge("first", "bad").add_edge("bad", END).compile(checkpointer=InMemorySaver()))
    run2 = ask(g2, "go", log, config=cfg("t2"))
    assert run2["failed_node"] == "bad" and [n["node"] for n in run2["nodes"]] == ["first"]
    s = summarise(read_traces(log))
    assert [f["failed_node"] for f in s["failures"]] == ["agent/agent", "bad"]
    text = format_summary(s)
    assert "failed node: agent/agent   (last finished node classify; next ['agent'])" in text and "failed node: bad" in text


def test_a_keyboard_interrupt_is_logged_then_raised_again(tmp_path):
    def slow(state):
        raise KeyboardInterrupt
    g = StateGraph(S).add_node("slow", slow).add_edge(START, "slow").add_edge("slow", END).compile()
    log = tmp_path / "t.jsonl"
    with pytest.raises(KeyboardInterrupt):
        ask(g, "go", log)
    rows = read_traces(log)
    assert len(rows) == 1 and rows[0]["status"] == "aborted" and rows[0]["error"] == "KeyboardInterrupt"
    s = summarise(rows)
    assert s["errors"] == 0 and s["status_counts"] == {"aborted": 1}    # stopped by the user, not a failure


def test_cost_uses_the_cached_input_price_and_is_none_for_a_model_without_a_price(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert price_model() == "gpt-4.1-mini"
    assert cost_usd(1000, 0) == 0.0004 and cost_usd(1000, 0, cache_read=1000) == 0.0001
    assert cost_usd(1000, 100, cache_read=400) == round((600 * 0.4 + 400 * 0.1 + 100 * 1.6) / 1e6, 6)
    assert cost_usd(10, 0, cache_read=50) == cost_usd(10, 0, cache_read=10)   # never more cached than input
    monkeypatch.setenv("OPENAI_MODEL", "some-other-model")
    assert price_model() is None and cost_usd(1000, 10) is None
    run = ask(hybrid_like(loop_graph([ping], {"name": "ping", "args": {"x": 1}, "id": "c1"})), "go", tmp_path / "t.jsonl")
    assert run["price_model"] is None and run["cost_usd"] is None     # the record says why there is no cost
    s = summarise(read_traces(tmp_path / "t.jsonl"))
    assert s["unpriced_runs"] == 1 and s["cost_total_usd"] == 0 and "1 run(s) of a model without a known price" in format_summary(s)


def test_summary_recomputes_cost_from_tokens_with_the_cached_price_and_keeps_the_recorded_total():
    old = {"run_id": "old", "status": "ok", "latency_s": 1, "tokens_in": 1000, "tokens_out": 0, "cache_read": 1000,
           "cost_usd": 0.0004, "nodes": [], "tool_runs": [], "events": []}      # written when cached input was charged at list price
    s = summarise([old])
    assert s["cost_total_usd"] == 0.0001 and s["cost_recorded_total_usd"] == 0.0004 and s["cache_read_total"] == 1000
    assert s["most_expensive"]["cost_usd"] == 0.0001 and s["most_expensive"]["cost_recorded_usd"] == 0.0004
    assert "as recorded in the log: total $0.0004" in format_summary(s)


def test_summary_survives_runs_without_nodes_and_lists_loop_budget_stops():
    rows = [{"run_id": "e1", "status": "error", "error": "boom", "latency_s": 0.1, "cost_usd": 0, "nodes": [], "tool_runs": [],
             "events": [], "input": "x", "route": {"architecture": None}}]
    s = summarise(rows)
    assert s["slowest_node_single"] is None and "no node finished in any run" in format_summary(s)   # no TypeError
    stopped = {"run_id": "b1", "status": "ok", "latency_s": 9, "cost_usd": 0.01, "input": "long request", "tool_runs": [],
               "route": {"architecture": "agent"}, "nodes": [{"node": "agent/agent", "end_s": 9, "dt_s": 9}],
               "events": [{"t": 8.9, "event": "budget_exhausted", "node": "agent", "limit": 12, "tool_results": 6, "usable": True}]}
    s = summarise(rows + [stopped])
    assert s["errors"] == 1 and s["runs_with_budget_stop"] == 1 and s["budget_stops"][0]["run_id"] == "b1"
    text = format_summary(s)
    assert "runs stopped by the loop budget (the run completed with the fallback message): 1" in text and "run b1 route" in text


def test_tool_calls_with_repeated_or_missing_ids_are_all_recorded(tmp_path):
    rounds = {"n": 0}

    def agent(state):
        rounds["n"] += 1
        if rounds["n"] <= 2:
            return {"messages": [AIMessage("", tool_calls=[{"name": "ping", "args": {"x": rounds["n"]}, "id": "same"}])]}
        return {"messages": [AIMessage("done")]}

    def route(state):
        return "tools" if state["messages"][-1].tool_calls else END
    g = (StateGraph(S).add_node("agent", agent).add_node("tools", ToolNode([ping])).add_edge(START, "agent")
         .add_conditional_edges("agent", route).add_edge("tools", "agent").compile())
    run = ask(g, "go", tmp_path / "t.jsonl")
    assert [c["args"]["x"] for c in run["tool_calls"]] == [1, 2] and len(run["tool_runs"]) == 2

    def two(state):
        return {"messages": [AIMessage("", tool_calls=[{"name": "a", "args": {}, "id": None}, {"name": "b", "args": {}, "id": None}])]}
    g2 = StateGraph(S).add_node("two", two).add_edge(START, "two").add_edge("two", END).compile()
    assert [c["name"] for c in ask(g2, "go", tmp_path / "t2.jsonl")["tool_calls"]] == ["a", "b"]


def test_the_answer_is_the_text_of_content_blocks_and_none_when_empty(tmp_path):
    def blocks(state):
        return {"messages": [AIMessage(content=[{"type": "text", "text": "hello"}, {"type": "text", "text": " world"}])]}
    g = StateGraph(S).add_node("n", blocks).add_edge(START, "n").add_edge("n", END).compile()
    assert ask(g, "go", tmp_path / "t.jsonl")["answer"] == "hello world"

    def empty(state):
        return {"messages": [AIMessage(content=[])]}
    g2 = StateGraph(S).add_node("n", empty).add_edge(START, "n").add_edge("n", END).compile()
    assert ask(g2, "go", tmp_path / "t.jsonl")["answer"] is None


def test_the_first_interrupt_of_a_run_is_kept(tmp_path):
    def one(state):
        interrupt({"question": "one", "actions": ["a1"]})

    def two(state):
        interrupt({"question": "two", "actions": ["a2"]})
    b = (StateGraph(S).add_node("one", one).add_node("two", two).add_edge(START, "one").add_edge(START, "two")
         .add_edge("one", END).add_edge("two", END))
    run = ask(b.compile(checkpointer=InMemorySaver()), "go", tmp_path / "t.jsonl")
    assert run["status"] == "interrupted" and run["interrupt"]["question"] == "one"


def test_summary_percentiles_at_the_experiment_size():
    rows = [{"run_id": str(i), "latency_s": float(i), "cost_usd": 0, "status": "ok"} for i in range(1, 31)]
    s = summarise(rows)
    assert s["latency_p50_s"] == 15.0 and s["latency_p95_s"] == 29.0      # nearest rank: ceil(0.5 * 30) = 15, ceil(0.95 * 30) = 29
    assert summarise(rows[:20])["latency_p95_s"] == 19.0


def test_trace_experiment_refuses_an_unknown_request_id_and_writes_repository_relative_paths(tmp_path, capsys):
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("trace_experiment", root / "scripts" / "trace_experiment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    req = tmp_path / "req.jsonl"
    req.write_text(json.dumps({"id": "c30", "text": "x", "complexity": "complex"}) + "\n", encoding="utf-8")
    assert mod.main(["--only", "c3", "--requests", str(req), "--out", str(tmp_path / "out")]) == 2   # a typo for c30
    assert "no request with id ['c3']" in capsys.readouterr().err and not (tmp_path / "out").exists()   # no meta.json entry with n=0
    assert mod.rel(root / "eval" / "x.jsonl") == "eval/x.jsonl"
    assert mod.rel(tmp_path / "a") == (tmp_path / "a").resolve().as_posix()


# ---------------------------------------------------------------- the tutorial's test (live)
@pytest.mark.live
def test_trace_written(tmp_path):
    graph = build_graph()
    run = run_traced(graph, {"messages": [HumanMessage("What is LoRA?")]},
                     {"configurable": {"thread_id": "m1"}}, Context(user_id="u1"),
                     log=tmp_path / "t.jsonl")
    assert run["status"] == "ok" and run["nodes"] and run["latency_s"] > 0
    assert run["tokens_in"] > 0 and run["cost_usd"] > 0 and len(run["llm_calls"]) >= 2   # the classifier and the answer at least
    assert {c["node"] for c in run["llm_calls"]} >= {"classify_complexity"}
    rows = read_traces(tmp_path / "t.jsonl")
    assert len(rows) == 1 and rows[0]["run_id"] == run["run_id"] and rows[0]["route"]["architecture"] in ("direct_answer", "workflow", "agent", "plan_execute")
