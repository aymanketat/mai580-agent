"""Stage 13: the test set, the metrics, the judge wiring and the driver's record shape.

Offline tests use a stub model and stub graphs; the one live test judges a trivially correct answer with the real model.
"""
import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import run_eval                                       # noqa: E402
from eval.run_eval import (Verdict, load_cases, mean_and_spread, route_ok, score_row, summarise_rows,  # noqa: E402
                           tools_ok)

TESTSET = ROOT / "eval" / "testset.jsonl"
ALL_TOOLS = {"search_papers", "get_paper", "format_citation", "get_citation_count", "check_citation", "search_abstracts",
             "list_library", "save_to_library", "remove_from_library", "export_bibliography"}
ROUTES = {"paper_lookup", "literature_search", "citation", "concept", "multi_step", "action", "other"}


# ---------------------------------------------------------------- the tutorial's test, then the coverage the task asks for
def test_testset_is_valid():
    cases = [json.loads(l) for l in open(TESTSET, encoding="utf-8")]
    assert len(cases) >= 40
    assert all({"id", "input", "route", "tools", "reference"} <= c.keys() for c in cases)


def test_testset_covers_every_route_every_tool_and_has_five_refusals():
    cases = load_cases(TESTSET)
    assert len({c["id"] for c in cases}) == len(cases), "ids are unique"
    assert {c["route"] for c in cases} == ROUTES
    for c in cases:
        assert c["route"] in ROUTES and all(t in ALL_TOOLS for t in c["tools"] + c.get("optional_tools", []))
        assert isinstance(c["tools"], list) and c["reference"].strip()
    covered = {t for c in cases for t in c["tools"] + c.get("optional_tools", []) + [t for alt in c.get("tools_alt", []) for t in alt]}
    assert covered == ALL_TOOLS, f"tools never expected: {ALL_TOOLS - covered}"
    assert sum(1 for c in cases if c.get("refuse")) >= 5
    library = [c["id"] for c in cases if c.get("group") == "library"]
    assert library == sorted(library) and len(library) == 5


def test_library_seed_matches_the_library_case_reference():
    seed = [json.loads(l) for l in open(ROOT / "eval" / "fixtures" / "library_seed.jsonl", encoding="utf-8")]
    ids = {e["arxiv_id"] for e in seed}
    assert ids == {"1706.03762", "2210.03629"}
    assert all({"arxiv_id", "title", "year", "tags", "added_at"} <= e.keys() for e in seed)
    lib01 = next(c for c in load_cases(TESTSET) if c["id"] == "lib01")
    assert all(i in lib01["reference"] for i in ids)


# ---------------------------------------------------------------- the metrics
def test_route_ok_accepts_the_label_or_its_alternative_only():
    case = {"route": "other", "route_alt": "concept"}
    assert route_ok(case, "other") and route_ok(case, "concept")
    assert not route_ok(case, "citation") and not route_ok(case, None)
    assert not route_ok({"route": "other"}, "concept")
    assert route_ok({"route": "concept", "route_alt": ["paper_lookup", "literature_search"]}, "literature_search")


def test_tools_ok_is_set_logic_with_alternatives_and_optional_extras():
    case = {"tools": ["search_papers"], "tools_alt": [["search_abstracts"]], "optional_tools": ["get_paper"]}
    assert tools_ok(case, ["search_papers"])
    assert tools_ok(case, ["search_papers", "get_paper", "search_papers"])      # repeats are one name
    assert tools_ok(case, ["search_abstracts"])                                  # the alternative set
    assert not tools_ok(case, [])                                                # nothing called
    assert not tools_ok(case, ["search_papers", "format_citation"])              # a call outside required + optional
    assert tools_ok({"tools": []}, []) and not tools_ok({"tools": []}, ["get_paper"])


def test_score_row_and_summaries_follow_the_tutorial():
    case = {"id": "x1", "route": "citation", "tools": ["format_citation"], "refuse": False}
    run = {"route": {"intent": "citation", "complexity": "complex"}, "tool_calls": [{"name": "search_papers", "args": {}},
           {"name": "format_citation", "args": {}}], "answer": "a", "latency_s": 2.0, "tokens_in": 1000, "tokens_out": 100,
           "cache_read": 0, "status": "ok"}
    row = score_row(case, run, Verdict(correct=True, reason="fine"))
    assert row["route_ok"] and not row["tools_ok"] and row["extra_calls"] == 1 and row["correct"] and not row["success"]
    assert row["cost"] == pytest.approx((1000 * 0.40 + 100 * 1.60) / 1e6)
    rows = [row, {**row, "id": "x2", "correct": False, "success": False, "route_ok": False, "latency": 4.0, "status": "budget", "refuse": True}]
    s = summarise_rows(rows)
    assert s["n"] == 2 and s["correct"] == 0.5 and s["route_ok"] == 0.5 and s["latency"] == 3.0 and s["errors"] == 1
    assert s["by_route"]["citation"] == {"n": 2, "route_ok": 1, "tools_ok": 0, "correct": 1, "success": 0} and s["refusals_correct"] == "0/1"
    spread = mean_and_spread([s, {**s, "correct": 1.0, "latency": 1.0}])
    assert spread["correct"] == {"mean": 0.75, "min": 0.5, "max": 1.0, "stdev": pytest.approx(0.3536, abs=1e-4)}
    assert spread["latency"]["min"] == 1.0 and spread["latency"]["max"] == 3.0


# ---------------------------------------------------------------- the judge wiring (stub model) and the driver's record
class _StubJudge:
    def __init__(self):
        self.seen = []

    def invoke(self, messages):
        self.seen.append(messages)
        return Verdict(correct="LoRA" in messages[-1].content.split("ANSWER:")[-1], reason="stub")


def test_judge_answer_sends_question_reference_and_answer_and_fails_an_empty_answer():
    judge = _StubJudge()
    v = run_eval.judge_answer("Q?", "LoRA ...", "It is LoRA.", judge)
    assert v.correct and judge.seen[0][0].content == run_eval.JUDGE_SYSTEM
    assert judge.seen[0][1].content == "QUESTION: Q?\nREFERENCE: LoRA ...\nANSWER: It is LoRA."
    assert not run_eval.judge_answer("Q?", "LoRA ...", None, judge).correct and len(judge.seen) == 1


def test_driver_fallback_reads_route_calls_and_results_from_the_final_state():
    from eval import version_driver as vd

    class Graph:
        checkpointer = None

        def stream(self, inputs, config, stream_mode="values", **kwargs):
            assert "context" not in kwargs                                   # a version without Context
            yield {"intent": "citation", "messages": [
                HumanMessage("q"), AIMessage("", tool_calls=[{"name": "format_citation", "args": {"arxiv_id": "1"}, "id": "c1"}]),
                ToolMessage('{"citation": "x"}', tool_call_id="c1", name="format_citation"), AIMessage("done")]}

    pieces = {"Context": None, "run_traced": None, "recursion_limit": 12, "budget_message": "I could not finish", "Command": None}
    row = vd.run_case(pieces, Graph(), {"id": "t", "input": "q"}, "thread", max_approvals=3)
    assert row["status"] == "ok" and row["route"] == {"intent": "citation", "complexity": None} and row["answer"] == "done"
    assert row["tool_calls"] == [{"name": "format_citation", "args": {"arxiv_id": "1"}}]
    assert row["tool_results"] == [{"name": "format_citation", "status": "success", "content": '{"citation": "x"}'}]
    assert row["approvals"] == 0 and row["tokens_in"] == 0 and row["latency_s"] >= 0


def test_driver_fallback_turns_a_budget_error_into_the_fallback_message_and_keeps_errors():
    from langgraph.errors import GraphRecursionError
    from eval import version_driver as vd

    class Budget:
        checkpointer = None

        def stream(self, *a, **k):
            raise GraphRecursionError("limit")
            yield                                                           # noqa: a generator that raises at once

    class Boom(Budget):
        def stream(self, *a, **k):
            raise RuntimeError("down")
            yield

    pieces = {"Context": None, "run_traced": None, "recursion_limit": 12, "budget_message": "I could not finish", "Command": None}
    b = vd.run_case(pieces, Budget(), {"id": "t", "input": "q"}, "thread", 3)
    assert b["status"] == "budget" and b["answer"] == "I could not finish" and b["budget_stop"]
    e = vd.run_case(pieces, Boom(), {"id": "t", "input": "q"}, "thread", 3)
    assert e["status"] == "error" and e["error"] == "RuntimeError: down" and e["answer"] is None


def test_driver_approves_a_pause_through_run_traced_and_counts_it():
    from eval import version_driver as vd

    class Cmd:
        def __init__(self, resume):
            self.resume = resume

    calls = []

    def run_traced(graph, inputs, config, context, log):
        calls.append(inputs)
        if len(calls) == 1:
            return {"status": "interrupted", "answer": None, "error": None, "route": {"intent": "action", "complexity": "complex"},
                    "tool_calls": [], "events": [{"event": "approval_requested"}]}
        return {"status": "ok", "answer": "saved", "error": None, "route": {"intent": "action", "complexity": "complex"},
                "tool_calls": [], "events": []}

    class State:
        values = {"messages": [HumanMessage("save"), AIMessage("", tool_calls=[{"name": "save_to_library", "args": {"arxiv_id": "1"}, "id": "c"}]),
                               ToolMessage('{"status": "saved"}', tool_call_id="c", name="save_to_library"), AIMessage("saved")]}

    class Graph:
        def get_state(self, config):
            return State()

    pieces = {"context": object(), "run_traced": run_traced, "recursion_limit": 14, "budget_message": "x", "Command": Cmd}
    row = vd.run_case(pieces, Graph(), {"id": "lib02", "input": "save"}, "thread", max_approvals=3)
    assert row["status"] == "ok" and row["approvals"] == 1 and isinstance(calls[1], Cmd) and calls[1].resume == {"action": "approve"}
    assert row["tool_calls"] == [{"name": "save_to_library", "args": {"arxiv_id": "1"}}] and row["answer"] == "saved"


def test_driver_stops_approving_at_the_limit():
    from eval import version_driver as vd

    class Cmd:
        def __init__(self, resume):
            self.resume = resume

    def always_paused(graph, inputs, config, context, log):
        return {"status": "interrupted", "answer": None, "error": None, "route": {"intent": "action", "complexity": None},
                "tool_calls": [], "events": []}

    class Graph:
        def get_state(self, config):
            class S:
                values = {"messages": []}
            return S()

    pieces = {"Context": None, "run_traced": always_paused, "recursion_limit": 14, "budget_message": "x", "Command": Cmd}
    row = vd.run_case(pieces, Graph(), {"id": "t", "input": "q"}, "thread", max_approvals=2)
    assert row["status"] == "interrupted" and row["approvals"] == 2


# ---------------------------------------------------------------- live
@pytest.mark.live
def test_judge_marks_a_matching_answer_correct_and_a_contradicting_one_wrong():
    ok = run_eval.judge_answer("How many authors does the LoRA paper have?", "8 authors (arXiv 2106.09685).",
                               "The LoRA paper (arXiv 2106.09685) has 8 authors.")
    bad = run_eval.judge_answer("How many authors does the LoRA paper have?", "8 authors (arXiv 2106.09685).",
                                "The LoRA paper has 3 authors.")
    assert ok.correct and not bad.correct and bad.reason


# ---------------------------------------------------------------- the failure categories (rules over the recorded rows)
def test_failure_categories_follow_the_documented_order():
    from eval.failure_analysis import categorise

    base = {"correct": False, "route_ok": True, "tools_ok": True, "status": "ok", "budget_stop": False,
            "answer": "The paper has 8 authors.", "tool_results": [{"name": "get_paper", "content": '{"arxiv_id": "2106.09685"}'}]}
    concept = {"route": "concept", "reference": "... Cites [2106.09685].", "refuse": False}
    lookup = {"route": "paper_lookup", "reference": "8 authors (arXiv 2106.09685).", "refuse": False}
    assert categorise({**base, "correct": True}, lookup) is None
    assert categorise({**base, "correct": True, "tools_ok": False}, lookup) == "trajectory only"
    assert categorise({**base, "route_ok": False}, lookup) == "misroute"
    assert categorise({**base, "status": "budget"}, lookup) == "gave up"
    assert categorise({**base, "answer": "I cannot access citation counts."}, lookup) == "gave up"
    assert categorise({**base, "answer": "I cannot find it."}, {**lookup, "refuse": True}) == "hallucination"   # declined as asked, judged wrong anyway
    assert categorise({**base, "tool_results": [{"name": "get_paper", "content": '{"error": "No paper 9999.99999 in the catalogue"}'}]}, lookup) == "bad arguments"
    assert categorise({**base, "tools_ok": False}, lookup) == "wrong tool"
    assert categorise({**base, "answer": "LoRA freezes the weights.", "tool_results": []}, concept) == "retrieval miss"
    assert categorise({**base, "answer": "LoRA freezes the weights [2106.09685] but wrongly.", "tool_results": []}, concept) == "hallucination"
    assert categorise({**base, "tool_results": [{"name": "search_papers", "content": '{"results": [{"arxiv_id": "1706.03762"}]}'}]}, lookup) == "retrieval miss"
    assert categorise(base, lookup) == "hallucination"


# ---------------------------------------------------------------- the hand-grading sheet and the agreement figure
def test_hand_grading_picks_twenty_spread_over_routes_and_measures_agreement(tmp_path):
    from eval import hand_grading as hg

    cases = load_cases(TESTSET)
    rows = [{"id": c["id"], "route": c["route"], "refuse": bool(c.get("refuse")), "correct": i % 3 != 0, "judge_reason": "r",
             "answer": f"answer {c['id']}"} for i, c in enumerate(cases)]
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    chosen = hg.sheet(rows_file, tmp_path / "sheet.md")
    assert len(chosen) == 20 and len({r["id"] for r in chosen}) == 20
    assert all(sum(1 for r in chosen if r["route"] == route) >= 2 for route in ROUTES)
    assert sum(1 for r in chosen if r["refuse"]) >= 2
    text = (tmp_path / "sheet.md").read_text(encoding="utf-8")
    assert "judge" not in text.split("## ")[1].lower() and chosen[0]["reference"][:40] in text     # blind: no verdicts; reference shown
    grades = {r["id"]: (i % 2 == 0) for i, r in enumerate(chosen)}
    (tmp_path / "grades.json").write_text(json.dumps({"grader": "test", "grades": grades}), encoding="utf-8")
    result = hg.agree(rows_file, tmp_path / "grades.json")
    agreed = sum(1 for r in chosen if grades[r["id"]] == r["correct"])
    assert result["n"] == 20 and result["agreed"] == agreed and result["agreement"] == round(agreed / 20, 3)
    assert result["judge_more_lenient"] + result["judge_stricter"] == 20 - agreed


def test_rescore_recomputes_trajectory_metrics_and_keeps_the_judge_verdicts(tmp_path, monkeypatch):
    import eval.run_eval as re13

    case = {"id": "c1", "input": "q", "route": "citation", "tools": ["format_citation"], "optional_tools": ["check_citation"], "reference": "r"}
    monkeypatch.setattr(re13, "load_cases", lambda path=None: [case])
    raw = {"id": "c1", "input": "q", "status": "ok", "route": {"intent": "citation", "complexity": "complex"},
           "tool_calls": [{"name": "check_citation", "args": {}}, {"name": "format_citation", "args": {}}], "answer": "a",
           "latency_s": 1.0, "tokens_in": 10, "tokens_out": 1, "cache_read": 0}
    (tmp_path / "raw_current_rep1.jsonl").write_text(json.dumps(raw) + "\n", encoding="utf-8")
    old_row = {**score_row({**case, "optional_tools": []}, raw, Verdict(correct=True, reason="judged once"))}
    assert not old_row["tools_ok"]                                           # scored before the correction: check_citation was an extra
    (tmp_path / "rows_current_rep1.jsonl").write_text(json.dumps(old_row) + "\n", encoding="utf-8")
    (tmp_path / "results_current.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
    re13.rescore(tmp_path, ["current"])
    new_row = json.loads((tmp_path / "rows_current_rep1.jsonl").read_text(encoding="utf-8"))
    assert new_row["tools_ok"] and new_row["success"] and new_row["correct"] and new_row["judge_reason"] == "judged once"
    assert (tmp_path / "scored_v1" / "rows_current_rep1.jsonl").exists() and json.loads((tmp_path / "results_current.json").read_text())["commit"] == "abc"


# ---------------------------------------------------------------- the second fix: search_abstracts returns distinct papers
def test_search_abstracts_returns_the_best_passage_of_each_paper_up_to_six(monkeypatch):
    from app import rag

    passages = [{"source": s, "start": i, "score": 1.0 - i / 100, "text": f"p{i} of {s}"}
                for i, s in enumerate(["A", "A", "B", "A", "C", "D", "B", "E", "F", "G", "H", "A"])]
    seen = {}
    monkeypatch.setattr(rag, "retrieve_docs", lambda q, k=4: (seen.setdefault("k", k), passages[:k])[1])
    out = rag.search_abstracts.invoke({"query": "topic"})
    assert seen["k"] == rag.TOOL_PAPERS * 3
    assert [o["source"] for o in out] == ["A", "B", "C", "D", "E", "F"]        # first (best) passage per paper, six papers
    assert out[0]["text"] == "p0 of A" and out[1]["text"] == "p2 of B"


def test_retrieval_miss_is_not_claimed_when_the_answer_cites_a_reference_id_cut_from_the_record():
    from eval.failure_analysis import categorise

    case = {"id": "ls", "route": "literature_search", "tools": ["search_abstracts"], "reference": "LoRA 2106.09685 is the paper."}
    base = {"correct": False, "route_ok": True, "tools_ok": True, "status": "ok", "budget_stop": False,
            "tool_results": [{"content": "[{\"source\": \"2005.14165\", \"text\": \"...cut at 500 characters"}]}
    cited = {**base, "answer": "LoRA (arXiv:2106.09685) and also LLaMA, which is not parameter-efficient."}
    assert categorise(cited, case) == "hallucination"          # the tool returned LoRA: the answer cites it
    missed = {**base, "answer": "The collection has no such paper."}
    assert categorise(missed, case) == "retrieval miss"


# ---------------------------------------------------------------- review fixes (Stage 13 code review)
def test_extra_calls_uses_min_calls_and_the_matched_set():
    from eval.run_eval import extra_calls, matched_set

    two_entries = {"tools": ["search_papers", "format_citation"], "tools_alt": [["format_citation"]], "optional_tools": ["check_citation"], "min_calls": 4}
    assert matched_set(two_entries, ["search_papers", "search_papers", "format_citation", "format_citation"]) == ["search_papers", "format_citation"]
    assert extra_calls(two_entries, ["search_papers", "search_papers", "format_citation", "format_citation"]) == 0
    assert extra_calls(two_entries, ["search_papers", "search_papers", "format_citation", "format_citation", "check_citation"]) == 1
    alt = {"tools": ["search_papers", "remove_from_library"], "tools_alt": [["remove_from_library"]], "optional_tools": ["get_paper"]}
    assert matched_set(alt, ["remove_from_library", "get_paper"]) == ["remove_from_library"]
    assert extra_calls(alt, ["remove_from_library", "get_paper"]) == 1              # measured against the matched set
    assert matched_set(alt, ["get_paper"]) is None and extra_calls(alt, ["get_paper"]) == 0


def test_a_run_that_did_not_finish_has_no_right_path_no_latency_and_counts_as_an_error():
    from eval.run_eval import mean_and_spread, summarise_rows

    case = {"id": "c", "route": "other", "tools": [], "reference": "r"}
    ok = score_row(case, {"status": "ok", "route": {"intent": "other"}, "tool_calls": [], "latency_s": 10.0, "tokens_in": 1, "tokens_out": 1}, Verdict(correct=True, reason=""))
    crashed = score_row(case, {"status": "error", "error": "boom", "route": {}, "tool_calls": [], "latency_s": 1140.0, "tokens_in": 0, "tokens_out": 0}, Verdict(correct=False, reason="no answer"))
    paused = score_row(case, {"status": "interrupted", "route": {"intent": "other"}, "tool_calls": [], "latency_s": 2.0}, Verdict(correct=False, reason="no answer"))
    assert ok["tools_ok"] and not crashed["tools_ok"] and not paused["tools_ok"]
    assert crashed["latency"] is None and paused["latency"] is None
    s = summarise_rows([ok, crashed, paused])
    assert s["latency"] == 10.0 and s["latency_p50"] == 10.0 and s["latency_n"] == 1 and s["errors"] == 2
    assert mean_and_spread([s, s])["latency"]["mean"] == 10.0


def test_cost_is_none_not_zero_when_the_model_has_no_price(monkeypatch):
    import eval.run_eval as re13

    monkeypatch.setattr(re13, "cost_usd", lambda *a, **k: None)
    row = score_row({"id": "c", "route": "other", "tools": [], "reference": "r"},
                    {"status": "ok", "route": {"intent": "other"}, "tool_calls": [], "latency_s": 1.0, "tokens_in": 100, "tokens_out": 10}, Verdict(correct=True, reason=""))
    assert row["cost"] is None
    s = re13.summarise_rows([row])
    assert s["cost"] is None and s["cost_total"] is None
    assert re13.mean_and_spread([s])["cost"]["mean"] is None


def test_rescore_keeps_every_earlier_scoring_and_records_it_in_meta(tmp_path, monkeypatch):
    import eval.run_eval as re13

    case = {"id": "c1", "input": "q", "route": "citation", "tools": ["format_citation"], "reference": "r"}
    monkeypatch.setattr(re13, "load_cases", lambda path=None: [case])
    raw = {"id": "c1", "status": "ok", "route": {"intent": "citation"}, "tool_calls": [{"name": "format_citation", "args": {}}, {"name": "check_citation", "args": {}}],
           "answer": "a", "latency_s": 1.0, "tokens_in": 1, "tokens_out": 1}
    (tmp_path / "raw_current_rep1.jsonl").write_text(json.dumps(raw) + "\n", encoding="utf-8")
    (tmp_path / "rows_current_rep1.jsonl").write_text(json.dumps(score_row(case, raw, Verdict(correct=True, reason="v"))) + "\n", encoding="utf-8")
    (tmp_path / "results_current.json").write_text(json.dumps({"commit": "abc"}), encoding="utf-8")
    first = re13.rescore(tmp_path, ["current"])
    case["optional_tools"] = ["check_citation"]
    second = re13.rescore(tmp_path, ["current"])
    assert first.name == "scored_v1" and second.name == "scored_v2"
    assert not json.loads((tmp_path / "scored_v1" / "rows_current_rep1.jsonl").read_text())["tools_ok"]   # the first scoring, untouched
    assert json.loads((tmp_path / "rows_current_rep1.jsonl").read_text())["tools_ok"]
    meta = json.loads((tmp_path / "meta_current.json").read_text())
    assert [r["kept_under"] for r in meta["rescores"]] == ["scored_v1", "scored_v2"] and all(r["testset_sha256"] for r in meta["rescores"])


def test_rescore_refuses_a_repeat_without_verdicts(tmp_path, monkeypatch):
    import eval.run_eval as re13

    monkeypatch.setattr(re13, "load_cases", lambda path=None: [{"id": "c1", "input": "q", "route": "other", "tools": [], "reference": "r"}])
    (tmp_path / "raw_current_rep1.jsonl").write_text(json.dumps({"id": "c1", "status": "ok", "route": {}, "tool_calls": []}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        re13.rescore(tmp_path, ["current"])


def test_a_smoke_run_writes_to_only_files():
    from eval.run_eval import suffix
    assert suffix("pl01,ls02") == "_only" and suffix(None) == ""


def test_snapshot_counts_skips_a_damaged_cache_file(tmp_path, monkeypatch):
    import eval.run_eval as re13

    cache = tmp_path / "data" / "cache" / "semantic_scholar"; cache.mkdir(parents=True)
    (cache / "1234.5678.json").write_text("[1, 2]", encoding="utf-8")
    (cache / "2345.6789.json").write_text(json.dumps({"data": {"citationCount": 7}, "retrieved_at": "2026-12-14"}), encoding="utf-8")
    monkeypatch.setattr(re13, "ROOT", tmp_path)
    out = tmp_path / "out"; out.mkdir()
    re13.snapshot_counts(out)
    assert json.loads((out / "counts_at_run.json").read_text()) == {"2345.6789": {"citation_count": 7, "retrieved": "2026-12-14"}}


def test_driver_gives_every_case_its_own_user_and_a_trace_log_of_its_own(tmp_path):
    import eval.version_driver as vd

    class Ctx:
        def __init__(self, user_id):
            self.user_id = user_id

    seen = {}

    def fake_run_traced(graph, inputs, config, context, log=None):
        seen["user"] = context.user_id; seen["log"] = log
        return {"status": "ok", "answer": "fine", "route": {"intent": "other", "complexity": "simple"}, "events": []}

    class Graph:
        def get_state(self, config):
            return type("S", (), {"values": {"messages": []}})()

    pieces = {"run_traced": fake_run_traced, "Context": Ctx, "Command": None, "recursion_limit": 14, "budget_message": None}
    row = vd.run_case(pieces, Graph(), {"id": "x", "input": "hi"}, "eval-current-r1-x", 3, trace_log=str(tmp_path / "t.jsonl"))
    assert row["status"] == "ok" and seen["user"] == "eval-current-r1-x" and seen["log"] == str(tmp_path / "t.jsonl")


def test_fallback_keeps_the_state_reached_before_a_budget_stop_or_an_error():
    import eval.version_driver as vd
    from langgraph.errors import GraphRecursionError

    class Graph:
        def __init__(self, exc):
            self.exc = exc

        def stream(self, inputs, config, stream_mode="values", **kw):
            yield {"messages": inputs["messages"], "intent": "paper_lookup"}
            raise self.exc

    pieces = {"budget_message": "budget", "Context": None}
    out = vd.run_fallback(pieces, Graph(GraphRecursionError("x")), "q", {}, None)
    assert out["status"] == "budget" and out["state"]["intent"] == "paper_lookup"
    out = vd.run_fallback(pieces, Graph(RuntimeError("down")), "q", {}, None)
    assert out["status"] == "error" and out["state"]["intent"] == "paper_lookup" and "down" in out["error"]


def test_driver_reads_the_inner_loop_when_a_run_was_cut():
    import eval.version_driver as vd
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    inner = [HumanMessage("q"), AIMessage("", tool_calls=[{"name": "save_to_library", "args": {"arxiv_id": "1"}, "id": "c1"}], id="a1"),
             ToolMessage("saved", tool_call_id="c1", name="save_to_library")]

    class Snap:
        def __init__(self, values, tasks=()):
            self.values, self.tasks = values, tasks

    class Task:
        def __init__(self, state):
            self.state = state

    class Graph:
        def get_state(self, config, subgraphs=False):
            if subgraphs:
                return Snap({"messages": [HumanMessage("q")]}, [Task(Snap({"messages": inner}))])
            return Snap({"messages": [HumanMessage("q")]})

    def run_traced(graph, inputs, config, context, log=None):
        return {"status": "interrupted", "answer": None, "route": {"intent": "action", "complexity": "complex"}, "events": []}

    pieces = {"run_traced": run_traced, "Context": None, "Command": lambda **kw: kw, "recursion_limit": 14, "budget_message": None}
    row = vd.run_case(pieces, Graph(), {"id": "x", "input": "q"}, "t", 0)
    assert row["status"] == "interrupted" and [c["name"] for c in row["tool_calls"]] == ["save_to_library"] and row["tool_results"][0]["content"] == "saved"


def test_driver_never_counts_an_id_less_message_twice_but_keeps_every_call():
    import eval.version_driver as vd
    from langchain_core.messages import AIMessage

    m = AIMessage("", tool_calls=[{"name": "a", "args": {}, "id": None}, {"name": "b", "args": {}, "id": None}])   # no message id
    calls, _ = vd._calls_and_results([m, m])
    assert [c["name"] for c in calls] == ["a", "b", "a", "b"]
    m2 = AIMessage("", tool_calls=[{"name": "a", "args": {}, "id": None}, {"name": "a", "args": {}, "id": None}], id="m")
    calls, _ = vd._calls_and_results([m2, m2])
    assert [c["name"] for c in calls] == ["a", "a"]                              # same message twice: once; two calls kept


def test_seeding_refuses_to_run_without_a_library_path(monkeypatch, tmp_path):
    import eval.version_driver as vd

    monkeypatch.delenv("LIBRARY_PATH", raising=False)
    with pytest.raises(RuntimeError):
        vd.seed_library(None)


def test_failure_categories_read_tool_errors_as_json_and_separate_run_errors():
    from eval.failure_analysis import categorise

    case = {"id": "pl08", "route": "paper_lookup", "tools": ["search_papers"], "reference": "cannot find", "refuse": True}
    verdict_text = {"correct": False, "route_ok": True, "tools_ok": True, "status": "ok", "budget_stop": False, "answer": "It is by Kirillov.",
                    "tool_results": [{"content": json.dumps({"verdict": "unverified", "detail": "no close title in the catalogue"})}]}
    assert categorise(verdict_text, case) == "hallucination"                     # a correct tool verdict is not an argument error
    bad_arg = {**verdict_text, "tool_results": [{"content": json.dumps({"error": "'abc' is not an arXiv id"})}]}
    assert categorise(bad_arg, case) == "bad arguments"
    crashed = {**verdict_text, "status": "error", "error": "OpenAIConnectionError: Connection error.", "answer": None, "tool_results": []}
    assert categorise(crashed, case) == "run error"
    paused = {**verdict_text, "status": "interrupted", "error": None, "answer": None, "tool_results": []}
    assert categorise(paused, case) == "gave up"


def test_required_ids_make_a_partial_retrieval_a_retrieval_miss():
    from eval.failure_analysis import categorise

    case = {"id": "ls02", "route": "literature_search", "tools": ["search_abstracts"], "reference": "Toolformer 2302.04761 and ReAct 2210.03629", "required_ids": ["2302.04761", "2210.03629"]}
    row = {"correct": False, "route_ok": True, "tools_ok": True, "status": "ok", "budget_stop": False, "answer": "Toolformer (2302.04761) and Reflexion (2303.11366).",
           "tool_results": [{"content": "[{\"source\": \"2302.04761\"}, {\"source\": \"2303.11366\"}]"}]}
    assert categorise(row, case) == "retrieval miss"
    row["tool_results"][0]["content"] = "[{\"source\": \"2302.04761\"}, {\"source\": \"2210.03629\"}]"
    assert categorise(row, case) == "hallucination"


def test_hand_grading_pick_does_not_depend_on_row_order_and_agree_validates():
    from eval.hand_grading import agree, pick

    rows = [{"id": c["id"], "route": c["route"], "refuse": c.get("refuse", False), "correct": True} for c in load_cases()]
    a = [r["id"] for r in pick(rows)]
    b = [r["id"] for r in pick(list(reversed(rows)))]
    assert a == b and len(a) == 20
    rows_file = Path(__file__).parent / "_rows.jsonl"
    try:
        rows_file.write_text(json.dumps({"id": "pl01", "correct": True}) + "\n", encoding="utf-8")
        grades = rows_file.with_name("_grades.json")
        grades.write_text(json.dumps({"grades": {"pl01": "true"}}), encoding="utf-8")
        with pytest.raises(ValueError):
            agree(rows_file, grades)
        grades.write_text(json.dumps({"grades": {"zz99": True}}), encoding="utf-8")
        with pytest.raises(ValueError):
            agree(rows_file, grades)
        grades.write_text(json.dumps({"grades": {"pl01": False}}), encoding="utf-8")
        assert agree(rows_file, grades)["judge_more_lenient"] == 1
    finally:
        rows_file.unlink(missing_ok=True); rows_file.with_name("_grades.json").unlink(missing_ok=True)


def test_search_papers_phrase_bonus_needs_whole_words():
    from app.tools import search_papers

    hits = [c["arxiv_id"] for c in search_papers.invoke({"query": "He"})["results"]]
    assert hits == ["1512.03385"]                                                # Kaiming He: not 'Themselves', not 'the Limits'
