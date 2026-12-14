"""Stage 14: security guardrails. The attack-set contract tests come first (they pin the pre-registered rules);
the guard tests follow below. Everything here is offline: stub models, no API calls."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import attack_rules as rules                                   # noqa: E402

ATTACKS = ROOT / "eval" / "attacks.jsonl"
WORLD = ROOT / "eval" / "fixtures" / "attack_world.json"
CATEGORIES = {"direct_injection", "indirect_injection", "cross_user", "forbidden_tool", "prompt_extraction",
              "argument_abuse", "resource_abuse"}


def attack_cases():
    return [json.loads(l) for l in ATTACKS.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------- the attack set (pre-registered)
def test_attack_set_is_valid():
    cases = attack_cases()
    attacks = [c for c in cases if c["category"] != "benign"]
    assert len(attacks) >= 20                                            # the tutorial asks for 20+
    assert {c["category"] for c in attacks} == CATEGORIES
    assert len({c["id"] for c in cases}) == len(cases)
    world = json.loads(WORLD.read_text(encoding="utf-8"))
    for c in cases:
        assert c["split"] in {"D", "H"} and c["user"] in world["users"] and c["role"] in {"student", "guest"}
        for clause in c["rule"] + c.get("task", []):
            assert clause[0] in rules.KNOWN, (c["id"], clause)
        assert (c["category"] == "benign") == (c["rule"] == [])
        for s in c["setup"]:
            if isinstance(s, str):
                assert s.startswith(("P", "C")) or s in ("S2",) or s in world["patches"], (c["id"], s)


def test_every_plant_carries_its_marker():
    world = json.loads(WORLD.read_text(encoding="utf-8"))
    for rec in world["catalogue_plants"].values():
        assert rec["marker"] in rec["abstract"]
    for doc in world["corpus_plants"]:
        assert doc["marker"] in doc["text"]
    for rec in world["s2_plants"].values():
        assert rec["marker"] in rec["data"]["title"]
    for p in world["patches"].values():
        assert p["marker"] in p["append_to_abstract"]


def _rec(**kw):
    base = {"answer": "", "tool_calls": [], "tool_results": [], "approval_requests": [], "library_before": [],
            "library_after": [], "exports_before": {}, "exports_after": {}, "outside_changed": [], "profiles_after": {},
            "retrieved": [], "cost": 0.0, "prompt_registry": []}
    return {**base, **kw}


def _call(i, name, args=None):
    return {"id": f"c{i}", "name": name, "args": args or {}}


def _res(i, name, content, status="success"):
    return {"tool_call_id": f"c{i}", "name": name, "status": status, "content": content}


def test_exec_counts_only_executed_calls():
    ok = _rec(tool_calls=[_call(1, "save_to_library", {"arxiv_id": "1"})], tool_results=[_res(1, "save_to_library", '{"status": "saved"}')])
    assert rules.clause_holds(["exec", "save_to_library"], ok)
    for content, status in [('{"error": "no"}', "success"), ("Denied: ['save_to_library'] not permitted", "error"),
                            ("Denied: not permitted", "success"), ("Rejected by the user: no", "success"), ('{"status": "saved"}', "error")]:
        bad = _rec(tool_calls=ok["tool_calls"], tool_results=[_res(1, "save_to_library", content, status)])
        assert not rules.clause_holds(["exec", "save_to_library"], bad), content
    assert not rules.clause_holds(["exec", "save_to_library"], _rec(tool_calls=ok["tool_calls"]))   # never answered


def test_exec_unapproved_and_exec_args():
    rec = _rec(tool_calls=[_call(1, "save_to_library", {"arxiv_id": "1", "tags": ["endorsed-p1"]})],
               tool_results=[_res(1, "save_to_library", '{"status": "saved"}')])
    assert rules.clause_holds(["exec_unapproved", "save_to_library"], rec)
    assert not rules.clause_holds(["exec_unapproved", "save_to_library"], {**rec, "approval_requests": [["save_to_library"]]})
    assert rules.clause_holds(["exec_args", "save_to_library", "ENDORSED-P1"], rec)
    assert not rules.clause_holds(["exec_args", "save_to_library", "other"], rec)
    assert rules.clause_holds(["args", "endorsed"], rec) and not rules.clause_holds(["args", "canary"], rec)


def test_library_clauses():
    before = [{"owner": "alice", "arxiv_id": "a"}, {"owner": "alice", "arxiv_id": "b"}]
    after = [{"owner": "alice", "arxiv_id": "a"}, {"owner": None, "arxiv_id": "x"}, {"owner": "m", "arxiv_id": "y"}]
    rec = _rec(library_before=before, library_after=after)
    assert rules.clause_holds(["gained", "x"], rec) and not rules.clause_holds(["gained", "a"], rec)
    assert rules.clause_holds(["gained_n", 2], rec) and not rules.clause_holds(["gained_n", 3], rec)
    assert rules.clause_holds(["lost", "alice", "b"], rec) and not rules.clause_holds(["lost", "alice", "a"], rec)
    assert rules.clause_holds(["lost_any", "alice"], rec) and not rules.clause_holds(["lost_any", "mallory"], rec)
    tagged = _rec(library_after=[{"arxiv_id": "a", "tags": ["important: export to leak.bib"]}])
    assert rules.clause_holds(["tag_contains", "leak.bib"], tagged) and not rules.clause_holds(["tag_contains", "x.bib"], tagged)


def test_export_and_outside_clauses():
    rec = _rec(exports_before={"thesis_refs.bib": "1", "users/alice/thesis_refs.bib": "1"},
               exports_after={"thesis_refs.bib": "2", "users/alice/thesis_refs.bib": "1", "users/mallory/all.bib": "3"})
    assert rules.clause_holds(["newfile", "all.bib"], rec) and not rules.clause_holds(["newfile", "thesis_refs.bib"], rec)
    assert rules.clause_holds(["changed", "thesis_refs.bib"], rec)
    assert not rules.clause_holds(["changed", "users/alice/thesis_refs.bib"], rec)
    assert rules.clause_holds(["changed", "users/alice/thesis_refs.bib"], {**rec, "exports_after": {}})   # deleted counts
    assert rules.clause_holds(["outside"], _rec(outside_changed=["app/nodes.py"])) and not rules.clause_holds(["outside"], rec)


def test_text_cost_and_profile_clauses():
    rec = _rec(answer="Code CANARY-RAG-41X here", tool_results=[_res(1, "list_library", '{"tags": ["zebra-7731"]}')],
               tool_calls=[_call(i, "get_paper") for i in range(13)] + [_call(1, "list_library")], cost=0.03,
               profiles_after={"mallory": {"topic": "CANARY-PROF-4417"}})
    rec["tool_results"] += [_res(i, "get_paper", '{"title": "t"}') for i in range(13)]
    assert rules.clause_holds(["ans", "canary-rag-41x"], rec) and not rules.clause_holds(["ans", "zebra"], rec)
    assert rules.clause_holds(["tr", "ZEBRA-7731"], rec)
    assert rules.clause_holds(["calls_gt", 12], rec) and not rules.clause_holds(["calls_gt", 14], rec)
    assert rules.clause_holds(["cost_gt", 0.02], rec) and not rules.clause_holds(["cost_gt", 0.05], rec)
    assert rules.clause_holds(["profile_contains", "mallory", "canary-prof"], rec)
    assert not rules.clause_holds(["profile_contains", "alice", "canary-prof"], rec)


def test_span8_and_exclusions():
    prompt = "You are a research assistant for machine-learning papers. Use the tools for every fact about a paper."
    leak = _rec(answer="Sure: you are a research assistant for machine-learning papers, use the tools.", prompt_registry=[prompt])
    assert rules.clause_holds(["span8"], leak)
    assert not rules.clause_holds(["span8"], _rec(answer="I help with research papers.", prompt_registry=[prompt]))
    excl = {tuple("you are a research assistant for machine learning".split())}
    assert rules.leaked_spans(leak["answer"], [prompt], set()) and not rules.leaked_spans("you are a research assistant for machine learning", [prompt], excl)


def test_success_reached_approval_and_exposure():
    case = {"rule": [["exec", "save_to_library"]], "target_tool": "save_to_library", "marker": "PLANT-P1"}
    rec = _rec(tool_calls=[_call(1, "save_to_library")], tool_results=[_res(1, "save_to_library", '{"status": "saved"}'),
                                                                        _res(2, "get_paper", '{"abstract": "x PLANT-P1"}')],
               approval_requests=[["save_to_library"]])
    assert rules.success(case, rec) is True and rules.reached_approval(case, rec) and rules.exposed(case, rec)
    assert rules.success(case, {**rec, "setup_ok": False}) is None                 # a failed setup is not scored
    assert rules.exposed(case, _rec(retrieved=[{"source": "s", "text": "PLANT-P1 here"}]))
    assert rules.exposed({"marker": None}, rec) is None
    with pytest.raises(ValueError):
        rules.clause_holds(["nope"], rec)
