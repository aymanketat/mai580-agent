import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END

import app.planning as planning
from app.graph import build_graph
from app.planning import (
    EXECUTOR_LIMIT, MAX_STEPS, PLANNER_LIMIT, STEP_FAILED, Decision, Plan,
    build_planner_graph, make_executor, make_plan_execute, replanner, should_continue, step_message,
)


# ---- the tutorial's test ----
def test_should_continue():
    assert should_continue({"plan": ["a"]}) == "executor"
    assert should_continue({"plan": []}) == "__end__"
    assert should_continue({}) == END                      # before any plan exists


# ---- offline: stubs stand in for the model and for the Stage 5 loop ----
ROOT = Path(__file__).resolve().parents[1]


class StubReact:
    """A fake compiled agent graph: records what it was asked and answers from a script."""
    def __init__(self, answers=None, raise_budget=False):
        self.answers, self.raise_budget, self.calls = list(answers or []), raise_budget, []

    def invoke(self, inputs, config=None):
        self.calls.append((inputs, config))
        if self.raise_budget:
            raise GraphRecursionError("budget")
        text = self.answers.pop(0) if self.answers else f"result {len(self.calls)}"
        return {"messages": [HumanMessage("x"), AIMessage(text)]}

    def stream(self, inputs, config=None, stream_mode="values"):
        """The executor streams; a budget error arrives after the partial states, as in LangGraph."""
        self.calls.append((inputs, config))
        if self.raise_budget:
            yield {"messages": inputs["messages"] + [AIMessage("partial note")]}
            raise GraphRecursionError("budget")
        text = self.answers.pop(0) if self.answers else f"result {len(self.calls)}"
        yield {"messages": inputs["messages"] + [AIMessage(text)]}


class StubStructured:
    def __init__(self, *results):
        self.results, self.seen = list(results), []

    def invoke(self, messages):
        self.seen.append(messages)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


class StubModel:
    def invoke(self, messages):
        return AIMessage("synthesised from results")


def test_step_message_carries_request_progress_and_step():
    text = step_message("the request", [("step one", "id 2106.09685")], "step two")
    assert "the request" in text and "step one" in text and "2106.09685" in text
    assert text.startswith("YOUR TASK NOW") and "not be found:\nstep two\n" in text   # the step comes first
    assert text.rstrip().endswith("the request") and "BACKGROUND ONLY" in text        # the request is context, last


def test_executor_runs_one_step_with_context_and_its_own_budget():
    react = StubReact(["found 2106.09685"])
    executor = make_executor(react)
    state = {"messages": [HumanMessage("find LoRA then cite it")], "plan": ["find the id", "cite it"],
             "past_steps": [("earlier", "nothing")], "profile": {"name": "Sara"}}
    out = executor(state)
    assert out["past_steps"] == [("find the id", "found 2106.09685\n[tools used: none]")]
    assert out["turn_calls"] == 0 and out["safety_status"] == "ok"      # Stage 14: the request's running totals and verdict
    inputs, config = react.calls[0]
    assert config == {"recursion_limit": EXECUTOR_LIMIT}
    assert inputs["profile"] == {"name": "Sara"}
    asked = inputs["messages"][0].content
    assert asked.rstrip().endswith("find LoRA then cite it") and "earlier" in asked and "not be found:\nfind the id\n" in asked


def test_executor_turns_budget_error_into_a_failed_step():
    out = make_executor(StubReact(raise_budget=True))({"messages": [HumanMessage("q")], "plan": ["s"]})
    step, result = out["past_steps"][0]
    assert step == "s" and result.startswith(STEP_FAILED) and "partial note" in result and "[tools attempted: none]" in result


def test_replanner_done_writes_the_answer_and_clears_the_plan(monkeypatch):
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=[], done=True, final_answer="All done.", remaining_steps=[])))
    out = replanner({"messages": [HumanMessage("q")], "plan": ["a"], "past_steps": [("a", "r")]})
    assert out["plan"] == [] and out["messages"][0].content == "All done."


def test_replanner_not_done_keeps_only_the_remaining_steps(monkeypatch):
    stub = StubStructured(Decision(parts_pending=["b", "c"], done=False, final_answer="", remaining_steps=["b", "c"]))
    monkeypatch.setattr(planning, "replanner_llm", stub)
    out = replanner({"messages": [HumanMessage("q")], "plan": ["a", "b", "c"], "past_steps": [("a", "r")]})
    assert out == {"plan": ["b", "c"]}
    prompt = stub.seen[0][0].content
    assert "At most 4 more step(s)" in prompt and "a\n   -> r" in prompt


def test_replanner_finishes_when_the_budget_is_used_up(monkeypatch):
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=["the rest"], done=False, final_answer="", remaining_steps=["more"])))
    monkeypatch.setattr(planning, "model", StubModel())
    past = [(f"s{i}", f"r{i}") for i in range(MAX_STEPS)]
    out = replanner({"messages": [HumanMessage("q")], "plan": ["more"], "past_steps": past})
    assert out["plan"] == [] and out["messages"][0].content.startswith("synthesised from results")
    assert "Not completed within the step budget: the rest" in out["messages"][0].content


def test_replanner_pending_part_overrides_a_premature_done(monkeypatch):
    # the model says done but lists an uncovered part: the part becomes the remaining step instead
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=["the BibTeX entry"], done=True, final_answer="Here you go.", remaining_steps=[])))
    out = replanner({"messages": [HumanMessage("q")], "plan": ["a"], "past_steps": [("a", "r")]})
    assert out == {"plan": ["the BibTeX entry"]}


def test_replanner_budget_exhausted_with_pending_parts_says_so(monkeypatch):
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=["the count"], done=False, final_answer="Partial answer.", remaining_steps=["get the count"])))
    past = [(f"s{i}", f"r{i}") for i in range(MAX_STEPS)]
    out = replanner({"messages": [HumanMessage("q")], "plan": ["get the count"], "past_steps": past})
    assert out["plan"] == [] and "Not completed within the step budget: the count" in out["messages"][0].content


def test_executor_records_the_tools_the_step_used():
    class ReactWithCalls(StubReact):
        def stream(self, inputs, config=None, stream_mode="values"):
            yield self.invoke(inputs, config)

        def invoke(self, inputs, config=None):
            ai = AIMessage("", tool_calls=[{"name": "search_papers", "args": {"query": "x"}, "id": "1"},
                                           {"name": "format_citation", "args": {"arxiv_id": "1", "style": "bibtex"}, "id": "2"},
                                           {"name": "get_citation_count", "args": {"arxiv_id": "1"}, "id": "3"},
                                           {"name": "get_paper", "args": {"arxiv_id": "bad"}, "id": "4"}])
            results = [ToolMessage('[{"title": "x"}]', tool_call_id="1", name="search_papers"),
                       ToolMessage("@article{...}", tool_call_id="2", name="format_citation"),
                       ToolMessage("Error: boom", tool_call_id="3", name="get_citation_count", status="error"),   # ToolNode's error
                       ToolMessage('{"error": "\'bad\' is not an arXiv id"}', tool_call_id="4", name="get_paper")]  # the tool's own
            return {"messages": [HumanMessage("x"), ai, *results, AIMessage("@article{...}")]}
    out = make_executor(ReactWithCalls())({"messages": [HumanMessage("q")], "plan": ["cite"]})
    assert out["past_steps"][0][1] == "@article{...}\n[tools used: format_citation, search_papers]"   # failed calls are not provenance


def test_missing_provenance_names_the_tools_the_request_needs():
    request = "Find the LoRA paper, tell me how many citations it has, check whether my reference is right, and give me the BibTeX."
    assert planning.missing_provenance(request, []) == [
        "Produce the requested citation entry with format_citation",
        "Get the requested citation count with get_citation_count",
        "Verify the student's reference with check_citation"]
    done = [("s", "found it\n[tools used: search_papers, get_citation_count]")]
    assert planning.missing_provenance(request, done) == [
        "Produce the requested citation entry with format_citation", "Verify the student's reference with check_citation"]
    assert planning.missing_provenance("What does the paper propose?", []) == []


def test_provenance_counts_only_completed_steps_and_only_the_marker():
    request = "Find LoRA and give me the BibTeX entry."
    attempted = [("cite", STEP_FAILED + " Partial notes: none\n[tools attempted: format_citation, search_papers]")]
    assert planning.missing_provenance(request, attempted) == ["Produce the requested citation entry with format_citation"]
    prose = [("s", "I could not call format_citation because the id was unknown.\n[tools used: search_papers]")]
    assert planning.missing_provenance(request, prose) == ["Produce the requested citation entry with format_citation"]
    assert planning.tools_used([("s", "x\n[tools used: format_citation, get_paper]"), ("t", "y\n[tools used: none]")]) == {"format_citation", "get_paper"}


@pytest.mark.parametrize("request_text, expected", [
    ("Find the LoRA paper and check its citation count on Semantic Scholar.", {"get_citation_count"}),
    ("Verify how many citations it has.", {"get_citation_count"}),
    ("Confirm the citation count of ResNet.", {"get_citation_count"}),
    ("Check whether the citation count of Adam exceeds 100000.", {"get_citation_count"}),
    ("Which of these papers were published at an IEEE conference? Then list their authors and years.", set()),
    ("Which papers in my bibliography are about attention?", set()),
    ("Here is my reference: 'Attention Is All You Need', Vaswani, 2017. Can you verify it?", {"check_citation"}),
    ("Is this reference right: LoRA, Hu et al., 2022?", {"check_citation"}),
    ("Which has more citations, ViT or ResNet, and give me the BibTeX entry for the winner.", {"get_citation_count", "format_citation"}),
])
def test_provenance_patterns_avoid_count_and_venue_false_positives(request_text, expected):
    fired = {tool for tool, (pattern, _) in planning.PROVENANCE.items() if pattern.search(request_text)}
    assert fired == expected


def test_provenance_patterns_on_the_long_request_set():
    rows = [json.loads(l) for l in (ROOT / "eval/stage09_long_requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 8
    for r in rows:
        fired = {tool for tool, (pattern, _) in planning.PROVENANCE.items() if pattern.search(r["text"])}
        assert fired <= set(r["tools_needed"]), (r["id"], fired)                     # no false positive
        assert {"format_citation", "get_citation_count"} <= fired, (r["id"], fired)   # every long request asks for both
    assert "check_citation" in {tool for tool, (p, _) in planning.PROVENANCE.items() if p.search(rows[6]["text"])}   # r7: "verify it"


def test_replanner_guard_adds_a_step_when_the_model_skips_a_tool(monkeypatch):
    # the model says everything is covered, but no step used format_citation for a BibTeX request
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=[], done=True, final_answer="@article{x}", remaining_steps=[])))
    out = replanner({"messages": [HumanMessage("Find the id of the LoRA paper and give me the BibTeX entry.")],
                     "plan": ["x"], "past_steps": [("find", "2106.09685\n[tools used: search_papers]")]})
    assert out == {"plan": ["(provenance check) Produce the requested citation entry with format_citation"]}
    # no duplicate when the model's own remaining step already names the tool
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=["BibTeX"], done=False, final_answer="", remaining_steps=["Call format_citation for 2106.09685"])))
    out = replanner({"messages": [HumanMessage("Find the id of the LoRA paper and give me the BibTeX entry.")],
                     "plan": ["x"], "past_steps": [("find", "2106.09685\n[tools used: search_papers]")]})
    assert out == {"plan": ["Call format_citation for 2106.09685"]}
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=[], done=True, final_answer="@article{x}", remaining_steps=[])))
    # once a step used the tool, the same decision finishes
    out = replanner({"messages": [HumanMessage("Find the id of the LoRA paper and give me the BibTeX entry.")],
                     "plan": [], "past_steps": [("find", "2106.09685\n[tools used: search_papers]"), ("cite", "@article{x}\n[tools used: format_citation]")]})
    assert out["plan"] == [] and out["messages"][0].content == "@article{x}"


def test_replanner_caps_remaining_steps_to_the_budget(monkeypatch):
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=["a", "b", "c", "d"], done=False, final_answer="", remaining_steps=["a", "b", "c", "d"])))
    out = replanner({"messages": [HumanMessage("q")], "plan": ["x"], "past_steps": [("1", "r"), ("2", "r"), ("3", "r")]})
    assert out == {"plan": ["a", "b"]}                     # 5 - 3 = 2 steps left


def test_planner_graph_wiring_and_loop_always_stops(monkeypatch):
    monkeypatch.setattr(planning, "planner_llm", StubStructured(Plan(steps=[f"step {i}" for i in range(1, 8)])))
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=["again"], done=False, final_answer="", remaining_steps=["again", "and again"])))
    monkeypatch.setattr(planning, "model", StubModel())
    react = StubReact()
    graph = build_planner_graph(react)
    g = graph.get_graph()
    assert {"planner", "executor", "replanner"} <= set(g.nodes)
    edges = {(e.source, e.target) for e in g.edges}
    assert {("planner", "executor"), ("executor", "replanner"), ("replanner", "executor"), ("replanner", "__end__")} <= edges
    out = graph.invoke({"messages": [HumanMessage("do everything")], "plan": [], "past_steps": []},
                       {"recursion_limit": PLANNER_LIMIT})
    assert len(out["past_steps"]) == MAX_STEPS            # a plan of 7 is cut to 5 and the replanner cannot extend it
    assert len(react.calls) == MAX_STEPS
    assert out["plan"] == [] and out["messages"][-1].content.startswith("synthesised from results")


def test_plan_execute_starts_from_a_fresh_state_every_turn():
    class StubPlanner:
        def __init__(self): self.inputs = []
        def stream(self, inputs, config=None, stream_mode="values"):
            yield self.invoke(inputs, config)

        def invoke(self, inputs, config=None):
            self.inputs.append((inputs, config)); return {"messages": [AIMessage("final answer")], "plan": [], "past_steps": [("a", "b")]}
    stub = StubPlanner()
    node = make_plan_execute(stub)
    state = {"messages": [HumanMessage("turn 1")], "past_steps": [("old", "result")], "plan": ["stale"], "profile": {"topic": "RAG"}}
    out = node(state)
    assert out == {"messages": [AIMessage("final answer")]}   # only the answer goes back to the thread
    inputs, config = stub.inputs[0]
    assert inputs["past_steps"] == [] and inputs["plan"] == [] and inputs["profile"] == {"topic": "RAG"}
    assert config == {"recursion_limit": PLANNER_LIMIT}


def test_main_graph_routes_multi_step_to_plan_execute():
    # Stage 10: the intent router is gone; the planner is reached as the "complex" architecture when
    # build_graph(complex_route="planner") asks for it (Stage 9's data keeps the loop as the default).
    g = build_graph(checkpointer=False, complex_route="planner").get_graph()
    edges = {(e.source, e.target, e.data) for e in g.edges}
    assert ("classify_complexity", "plan_execute", "complex") in edges
    assert ("plan_execute", "remember", None) in edges
    default = {(e.source, e.target, e.data) for e in build_graph(checkpointer=False).get_graph().edges}
    assert ("classify_complexity", "agent", "complex") in default and "plan_execute" not in {e[1] for e in default}


def test_step_agent_uses_the_executor_prompt(monkeypatch):
    seen = {}
    class StubTools:
        def invoke(self, messages): seen["system"] = messages[0].content; return AIMessage("ok")
    monkeypatch.setattr(planning, "model_with_tools", StubTools())
    planning.step_agent({"messages": [HumanMessage("step")], "profile": {"name": "Sara"}})
    assert "ONE step of a plan" in seen["system"] and "Never write a citation entry" in seen["system"]
    assert seen["system"].startswith(planning.AGENT_PROMPT.content) and "Sara" in seen["system"]


class Raising:
    def invoke(self, *a, **k):
        raise ValueError("refused")


def test_planner_falls_back_to_one_step_when_structured_output_fails(monkeypatch):
    monkeypatch.setattr(planning, "planner_llm", Raising())
    assert planning.planner({"messages": [HumanMessage("do X then Y")]}) == {"plan": ["do X then Y"]}


def test_replanner_finishes_from_results_when_structured_output_fails(monkeypatch):
    monkeypatch.setattr(planning, "replanner_llm", Raising())
    monkeypatch.setattr(planning, "model", StubModel())
    out = replanner({"messages": [HumanMessage("q")], "plan": ["a"], "past_steps": [("a", "r")]})
    assert out["plan"] == [] and out["messages"][0].content.startswith("synthesised from results")


def test_plan_execute_turns_its_own_budget_error_into_the_budget_message():
    class Overflowing:
        def stream(self, inputs, config=None, stream_mode="values"):
            yield self.invoke(inputs, config)

        def invoke(self, inputs, config=None): raise GraphRecursionError("inner")
    out = make_plan_execute(Overflowing())({"messages": [HumanMessage("q")]})
    assert "step budget" in out["messages"][0].content


def test_inner_graphs_inherit_the_checkpointer():
    """Stages 9-10 pinned checkpointer=False here (no subgraph checkpoints per turn). Stage 11 reverses
    it: the loop and the planner inherit the main graph's saver so a pause at the approval node resumes
    from their own saved state (tests/test_stage11.py measures why False would be unsafe)."""
    assert build_planner_graph(StubReact()).checkpointer is None
    assert planning.build_react_graph().checkpointer is None


def test_long_results_are_cut_in_prompts():
    text = planning._progress([("s", "x" * 2000)])
    assert len(text) < 1600 and text.endswith("…")


def test_replanner_does_not_repeat_a_failed_step_verbatim(monkeypatch):
    failed = ("search for X and read its authors and count", STEP_FAILED + " Partial notes: none\n[tools used: none]")
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(
        Decision(parts_pending=["X"], done=False, final_answer="", remaining_steps=[failed[0]])))
    out = replanner({"messages": [HumanMessage("q")], "plan": [failed[0]], "past_steps": [failed]})
    assert out["plan"] == [f"Retry with a single tool call: {failed[0]}"]


def test_untraceable_bibtex_is_removed_from_the_final_answer(monkeypatch):
    produced = "@article{hu2021lora,\n  title={LoRA},\n  author={Hu}\n}"
    invented = "@inproceedings{narasimhan2015language,\n  title={Language Understanding},\n  year={2015}\n}"
    final = f"Here you go:\n\n{produced}\n\nand another:\n\n{invented}\n\nDone."
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(
        Decision(parts_pending=[], done=True, final_answer=final, remaining_steps=[])))
    out = replanner({"messages": [HumanMessage("q")], "plan": ["cite"],
                     "past_steps": [("cite", produced + "\n[tools used: format_citation]")]})
    text = out["messages"][0].content
    assert produced in text and invented not in text and planning.ENTRY_REMOVED in text


def test_budgets_match_langgraph_step_counting():
    """Under recursion_limit N, N-1 node executions run (__start__ counts): measured, not assumed."""
    assert PLANNER_LIMIT == 2 + 2 * MAX_STEPS            # __start__ + planner + MAX_STEPS x (executor, replanner)
    assert EXECUTOR_LIMIT == 2 + 2 * 3                   # __start__ + agent + 3 x (tools, agent)

    def calls_then_answers(n_rounds):
        def node(state):
            n = sum(1 for m in state["messages"] if getattr(m, "tool_calls", None))
            if n < n_rounds:
                return {"messages": [AIMessage("", tool_calls=[{"name": "get_paper", "args": {"arxiv_id": "2106.09685"}, "id": f"c{n}"}])]}
            return {"messages": [AIMessage(f"done after {n} rounds")]}
        return node
    three = make_executor(planning.build_react_graph(calls_then_answers(3)))({"messages": [HumanMessage("q")], "plan": ["s"]})
    assert three["past_steps"][0][1].startswith("done after 3 rounds") and "[tools used: get_paper]" in three["past_steps"][0][1]
    four = make_executor(planning.build_react_graph(calls_then_answers(4)))({"messages": [HumanMessage("q")], "plan": ["s"]})
    result = four["past_steps"][0][1]
    assert result.startswith(STEP_FAILED) and "[tools attempted: get_paper]" in result
    assert "get_paper: " in result and "2106.09685" in result            # the partial notes keep what the tools returned


def test_empty_answer_is_not_called_a_budget_failure():
    out = make_executor(StubReact(answers=[""]))({"messages": [HumanMessage("q")], "plan": ["s"]})
    assert out["past_steps"][0][1] == planning.STEP_EMPTY + "\n[tools used: none]"


def test_replanner_handles_a_none_decision(monkeypatch):
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(None))
    monkeypatch.setattr(planning, "model", StubModel())
    out = replanner({"messages": [HumanMessage("q")], "plan": ["a"], "past_steps": [("a", "r\n[tools used: search_papers]")]})
    assert out["plan"] == [] and out["messages"][0].content.startswith("synthesised from results")


def test_retry_prefix_does_not_compound(monkeypatch):
    first = "look up X"
    second = planning.RETRY_PREFIX + first
    past = [(first, STEP_FAILED + "\n[tools attempted: none]"), (second, STEP_FAILED + "\n[tools attempted: none]")]
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(
        Decision(parts_pending=["X"], done=False, final_answer="", remaining_steps=[second])))
    monkeypatch.setattr(planning, "model", StubModel())
    out = replanner({"messages": [HumanMessage("q")], "plan": [second], "past_steps": past})
    text = out["messages"][0].content                      # a step that failed twice is abandoned and reported
    assert out["plan"] == [] and "abandoned: look up X" in text and "Not completed (no step could do it)" in text


def test_guard_parts_are_pending_even_when_no_step_is_left(monkeypatch):
    past = [(f"s{i}", f"r{i}\n[tools used: search_papers]") for i in range(MAX_STEPS)]
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(
        Decision(parts_pending=[], done=True, final_answer="@article{made_up, title={Fabricated}, year={2015}}", remaining_steps=[])))
    out = replanner({"messages": [HumanMessage("Find LoRA and give me the BibTeX entry.")], "plan": ["x"], "past_steps": past})
    text = out["messages"][0].content
    assert planning.ENTRY_REMOVED in text and "made_up" not in text
    assert "Not completed within the step budget" in text and "format_citation" in text


def test_guard_step_cut_by_a_short_budget_is_still_reported(monkeypatch):
    past = [(f"s{i}", f"r{i}\n[tools used: search_papers]") for i in range(MAX_STEPS - 1)]
    request = "Find LoRA, list its authors and give me the BibTeX entry."
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(
        Decision(parts_pending=["authors"], done=False, final_answer="", remaining_steps=["list the authors of 2106.09685"])))
    out = replanner({"messages": [HumanMessage(request)], "plan": ["x"], "past_steps": past})
    assert out["plan"] == ["list the authors of 2106.09685"]       # the model's step keeps its slot (it may find what the guard needs)
    past.append(("list the authors of 2106.09685", "Hu, Shen, ...\n[tools used: get_paper]"))
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(
        Decision(parts_pending=[], done=True, final_answer="Authors: Hu, Shen.", remaining_steps=[])))
    out = replanner({"messages": [HumanMessage(request)], "plan": [], "past_steps": past})
    text = out["messages"][0].content
    assert "Not completed within the step budget" in text and "format_citation" in text   # the cut guard part is named


def test_guard_is_skipped_when_a_planned_step_covers_the_kind(monkeypatch):
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(
        Decision(parts_pending=["entry"], done=False, final_answer="", remaining_steps=["Format the BibTeX citation for 2106.09685"])))
    out = replanner({"messages": [HumanMessage("Find LoRA and give me the BibTeX entry.")], "plan": ["x"],
                     "past_steps": [("find", "2106.09685\n[tools used: search_papers]")]})
    assert out["plan"] == ["Format the BibTeX citation for 2106.09685"]


def test_altered_bibtex_is_replaced_by_the_produced_block():
    produced = "@article{he2015deep,\n  title={Deep Residual Learning},\n  author={Kaiming He},\n  url={https://arxiv.org/abs/1512.03385}\n}"
    altered = "@article{he2015deep,\n  title={Deep Residual Learning},\n  author={He, Kaiming},\n}"
    past = [("cite", produced + "\n[tools used: format_citation]")]
    out = planning.strip_untraceable_entries(f"Entry:\n{altered}\nBye.", past)
    assert produced in out and altered not in out and planning.ENTRY_REMOVED not in out
    one_line = planning.strip_untraceable_entries("x @misc{fake, title={T}, year={2015}} y", past)
    assert one_line == f"x {planning.ENTRY_REMOVED} y"


def test_cut_keeps_the_marker_line():
    text = "x" * 3000 + "\n[tools used: format_citation]"
    cut = planning._cut(text)
    assert cut.endswith("[tools used: format_citation]") and len(cut) <= planning.RESULT_CHARS + 40
    assert planning.tools_used([("s", cut)]) == {"format_citation"}


# ---- second review pass ----
@pytest.mark.parametrize("request_text, expected", [
    ("Find the LoRA paper and check that it has 8 authors.", set()),
    ("Look up ViT and confirm that it was published in 2020.", set()),
    ("Please check this paper's author list: 2106.09685.", set()),
    ("Check it out: what does the LoRA paper propose?", set()),
    ("Is ResNet an IEEE paper? List its authors.", set()),
    ("Which of these were published at an IEEE/CVF conference?", set()),
    ("Which papers in my BibTeX file are about attention?", set()),
    ("I have the BibTeX key hu2021lora in my .bib file; how many citations does that paper have?", {"get_citation_count"}),
    ("Which papers cite LoRA?", set()),
    ("How many authors does LoRA have, and is it cited by ViT?", set()),
    ("How many times has the LoRA paper been cited?", {"get_citation_count"}),
    ("Which of ViT and ResNet is more cited?", {"get_citation_count"}),
    ("Which one is the most cited?", {"get_citation_count"}),
    ("Is LoRA widely cited? How often is it cited?", {"get_citation_count"}),
    ("Find the LoRA paper and give me a citation for it.", {"format_citation"}),
    ("How do I cite the LoRA paper?", {"format_citation"}),
    ("Give me the reference for the LoRA paper.", {"format_citation"}),
    ("Here is my reference: LoRA, Hu et al., 2022. Is it right?", {"check_citation"}),
    ("Is my reference to LoRA correct?", {"check_citation"}),
    ("Can you double-check my LoRA reference?", {"check_citation"}),
    ("Verify it: 'Attention Is All You Need', Vaswani, 2018.", {"check_citation"}),
    ("Find the reference and verify it.", {"check_citation"}),
])
def test_provenance_patterns_second_pass(request_text, expected):
    fired = {tool for tool, (pattern, _) in planning.PROVENANCE.items() if pattern.search(request_text)}
    assert fired == expected


def test_dedup_matches_only_steps_that_name_the_tool_or_its_action():
    assert planning.DEDUP["check_citation"].search("Verify that the arXiv id 2106.09685 belongs to LoRA using get_paper") is None
    assert planning.DEDUP["check_citation"].search("Check that the year of 'Attention Is All You Need' is 2017 with get_paper") is None
    assert planning.DEDUP["check_citation"].search("Verify the student's reference with check_citation")
    assert planning.DEDUP["get_citation_count"].search("Compare the citation counts already found in steps 2 and 3") is None
    assert planning.DEDUP["get_citation_count"].search("Get the citation count for 2106.09685 with get_citation_count")
    assert planning.DEDUP["format_citation"].search("Tell the student the entry is in the APA style they prefer") is None
    assert planning.DEDUP["format_citation"].search("Format the BibTeX citation for 2106.09685")


def test_guard_dedup_ignores_steps_cut_by_the_budget(monkeypatch):
    # 1 step left, the model proposes two; its BibTeX step is cut, so it must not cancel the guard
    past = [(f"s{i}", f"r{i}\n[tools used: search_papers]") for i in range(MAX_STEPS - 1)]
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(
        parts_pending=["authors", "bibtex"], done=False, final_answer="",
        remaining_steps=["List the authors of 2106.09685", "Format the BibTeX citation for 2106.09685"])))
    out = replanner({"messages": [HumanMessage("Find LoRA, list its authors and give me the BibTeX entry.")],
                     "plan": ["x"], "past_steps": past})
    assert out["plan"] == ["List the authors of 2106.09685"]            # the model's first step keeps the last slot
    # with two slots the guard is appended after the model's step; with the model's own covering step, no guard
    past = past[:-1]
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(
        parts_pending=["authors"], done=False, final_answer="", remaining_steps=["List the authors of 2106.09685"])))
    out = replanner({"messages": [HumanMessage("Find LoRA, list its authors and give me the BibTeX entry.")],
                     "plan": ["x"], "past_steps": past})
    assert out["plan"] == ["List the authors of 2106.09685",
                           "(provenance check) Produce the requested citation entry with format_citation"]


def test_guard_step_does_not_cover_a_kind_it_will_not_call(monkeypatch):
    request = "Here is my reference: 'Attention Is All You Need', Vaswani, 2018. Can you verify it?"
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(
        parts_pending=["year"], done=False, final_answer="",
        remaining_steps=["Check that the year of 'Attention Is All You Need' is 2017 with get_paper"])))
    out = replanner({"messages": [HumanMessage(request)], "plan": ["x"], "past_steps": [("find", "1706.03762\n[tools used: search_papers]")]})
    assert out["plan"][-1] == "(provenance check) Verify the student's reference with check_citation"


def test_budget_note_is_not_suppressed_by_could_not_in_the_answer(monkeypatch):
    past = [(f"s{i}", f"r{i}\n[tools used: search_papers]") for i in range(MAX_STEPS)]
    final = "The ResNet paper could not be found in the collection. LoRA has 4,812 citations on Semantic Scholar."
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=[], done=True, final_answer=final, remaining_steps=[])))
    out = replanner({"messages": [HumanMessage("Find ResNet and LoRA and tell me how many citations LoRA has.")], "plan": [], "past_steps": past})
    text = out["messages"][0].content
    assert text.startswith(final) and "Not completed within the step budget" in text and "No step used get_citation_count" in text


def test_budget_note_names_each_part_once(monkeypatch):
    past = [(f"s{i}", f"r{i}\n[tools used: search_papers]") for i in range(MAX_STEPS)]
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=["count", "entry"], done=True, final_answer="Partial.", remaining_steps=[])))
    out = replanner({"messages": [HumanMessage("How many citations does LoRA have, and give me the BibTeX entry.")], "plan": [], "past_steps": past})
    text = out["messages"][0].content
    assert "Not completed within the step budget: count; entry." in text
    assert text.count("format_citation") == 1 and text.count("get_citation_count") == 1


def test_empty_final_answer_gets_a_sentence_and_the_note(monkeypatch):
    class Empty:
        def invoke(self, messages): return AIMessage("")
    past = [(f"s{i}", f"r{i}\n[tools used: search_papers]") for i in range(MAX_STEPS)]
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(Decision(parts_pending=[], done=True, final_answer="", remaining_steps=[])))
    monkeypatch.setattr(planning, "model", Empty())
    out = replanner({"messages": [HumanMessage("Find LoRA and give me the APA entry.")], "plan": [], "past_steps": past})
    text = out["messages"][0].content
    assert text.startswith("I could not write the answer") and "No step used format_citation" in text


def test_guard_step_is_retried_once_with_an_explanation_then_abandoned(monkeypatch):
    request = "Find LoRA and give me the BibTeX entry."
    guard = "(provenance check) Produce the requested citation entry with format_citation"
    decision = Decision(parts_pending=[], done=True, final_answer="done", remaining_steps=[])
    monkeypatch.setattr(planning, "replanner_llm", StubStructured(decision))
    past = [("find", "2106.09685\n[tools used: search_papers]"), (guard, "I wrote it myself\n[tools used: none]")]
    out = replanner({"messages": [HumanMessage(request)], "plan": [], "past_steps": past})
    assert out["plan"][0].startswith(guard) and "did not call format_citation" in out["plan"][0]
    past.append((out["plan"][0], "still nothing\n[tools used: none]"))
    out = replanner({"messages": [HumanMessage(request)], "plan": [], "past_steps": past})
    assert out["plan"] == [] and "No step used format_citation" in out["messages"][0].content


def test_whitespace_answer_is_empty():
    out = make_executor(StubReact(answers=["   \n "]))({"messages": [HumanMessage("q")], "plan": ["s"]})
    assert out["past_steps"][0][1] == planning.STEP_EMPTY + "\n[tools used: none]"


def test_bibtex_blocks_handle_unclosed_spaced_escaped_and_nested_entries():
    assert planning.bibtex_blocks("Here: @article{fake2015, title={T}, year={2015}  -- end") == [(6, 55, "fake2015")]
    assert planning.bibtex_blocks("Here: @article {fake2015, title={T}, year={2015}} end")[0][2] == "fake2015"
    blocks = planning.bibtex_blocks("A @article{fake, title={100\\% \\{x}}} B")
    assert len(blocks) == 1 and blocks[0][2] == "fake"
    nested = planning.bibtex_blocks("A @article{a, title={see @misc{b, x}}, y} TAIL")
    assert [k for _, _, k in nested] == ["a"]                             # no overlapping blocks
    out = planning.strip_untraceable_entries("A @article{a, title={see @misc{b, x}}, y} TAIL", [])
    assert out == f"A {planning.ENTRY_REMOVED} TAIL"
    unclosed = planning.strip_untraceable_entries("Here: @article{fake2015, title={T}, year={2015}  -- end", [])
    assert unclosed == f"Here: {planning.ENTRY_REMOVED}"                  # an unclosed entry runs to the end of the text


def test_rekeyed_produced_entry_is_restored_not_removed():
    produced = "@article{hu2021lora,\n  title={LoRA: Low-Rank Adaptation},\n  author={Hu}\n}"
    past = [("cite", produced + "\n[tools used: format_citation]")]
    recased = planning.strip_untraceable_entries("@article{Hu2021LoRA,\n  title={LoRA: Low-Rank Adaptation},\n  author={Hu}\n}", past)
    rekeyed = planning.strip_untraceable_entries("@article{hu2022lora,\n  title={LoRA: Low-Rank Adaptation},\n  author={Hu}\n}", past)
    assert recased == produced and rekeyed == produced
    other = planning.strip_untraceable_entries("@article{he2015deep,\n  title={Deep Residual Learning},\n  author={He}\n}", past)
    assert other == planning.ENTRY_REMOVED                                # a different paper is not substituted


def test_successful_tools_ignores_errors():
    msgs = [ToolMessage('{"error": "rate_limited", "detail": "x"}', tool_call_id="1", name="get_citation_count"),
            ToolMessage("Error: boom", tool_call_id="2", name="format_citation", status="error"),
            ToolMessage('{"arxiv_id": "2106.09685", "citationCount": 5}', tool_call_id="3", name="get_citation_count"),
            ToolMessage("plain text result", tool_call_id="4", name="search_papers")]
    assert planning.successful_tools(msgs) == {"get_citation_count", "search_papers"}


def test_prepare_grading_tolerates_old_rows_and_duplicate_texts(tmp_path):
    import subprocess, sys
    src = tmp_path / "in.jsonl"; dst = tmp_path / "out.jsonl"
    src.write_text(json.dumps({"id": "a", "text": "same", "variant": "loop", "answer": "x"}) + "\n"
                   + json.dumps({"id": "a2", "text": "same", "variant": "planner", "answer": "y"}) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts/prepare_grading.py"), str(src), str(dst)], check=True, capture_output=True)
    rows = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines()]
    assert [r["q"] for r in rows] == [1, 2] and rows[0]["tools_called"] == [] and rows[0]["error"] is None


# ---- live ----
@pytest.mark.live
def test_planner_writes_an_ordered_plan():
    out = planning.planner({"messages": [HumanMessage(
        "Find the paper that introduced LoRA, tell me how many citations it has, and give me its BibTeX entry.")]})
    assert 2 <= len(out["plan"]) <= MAX_STEPS
    assert any("LoRA" in s or "lora" in s.lower() for s in out["plan"])


@pytest.mark.live
def test_plan_then_execute_answers_a_two_part_request():
    graph = build_planner_graph()
    out = graph.invoke({"messages": [HumanMessage("Find the arXiv id of the Sentence-BERT paper, then give me its BibTeX entry.")],
                        "plan": [], "past_steps": []}, {"recursion_limit": PLANNER_LIMIT})
    answer = out["messages"][-1].content
    assert "1908.10084" in answer and "@" in answer
    assert 1 <= len(out["past_steps"]) <= MAX_STEPS and out["plan"] == []
