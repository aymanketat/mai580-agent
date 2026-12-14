"""Stage 12: tracing and run logs.

1 live test = the tutorial's test_trace_written (its question adapted to use case B). The rest run
offline with stub graphs: emit() outside a run, events from a tool inside a wrapped subgraph, the
record's nodes / tool calls / tool runs, model-call attribution to the node that made it (fake chat
model, and the callback handler directly), tool errors, the four statuses, a pause and its resume
as two runs, key-shaped strings masked in the log, a graph without a checkpointer, the project's
step budget as the default, the deployed graph with the Stage 10/11 stubs, the summary numbers and
the eval/summary.py command."""
import json
import uuid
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
from app.graph import RECURSION_LIMIT, build_graph
from app.monitor import (PRICE_PER_1M, TraceCallbacks, cost_usd, emit, format_summary, read_traces, redact,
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
    assert read_traces(tmp_path / "t.jsonl")[0]["error"] == "ValueError: no catalogue"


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
    third = run_traced(g, Command(resume="approve"), cfg(), log=log)   # a bare resume value
    assert third["input"] == "approve"
    assert run_traced(g, None, cfg(), log=log)["kind"] == "continue"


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
    assert [n["node"] for n in run["nodes"]] == ["load_profile", "classify_complexity", "direct_answer/direct_answer", "direct_answer", "remember"]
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
    for needle in ("runs: 5", "error rate 20.0%", "runs with a tool error: 0", "p50 3.00s", "p95 10.00s", "search_papers x4", "agent 4, workflow 1",
                   "slowest node (single execution): agent/agent 9.50s in run r5", "most expensive request: $0.02000",
                   "failures: 1", "[budget] run r5 last node agent/agent"):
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
