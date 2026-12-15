"""Stage 16: the improvement graph. The agent never rewrites and deploys itself: it proposes ONE change to an editable
field, the change is measured on the fixed test set and attack set, a gate checks it is better and not less safe, a
human approves or rejects it (interrupt), and only then is a new version saved, with every earlier version kept for
rollback.

    collect -> propose -(valid)-> test -(gate: approve)-> approve [interrupt: the human] -> deploy -> END
                       -(invalid)-> END   -(gate: reject or inconclusive)-> END

The graph is compiled with a checkpointer (SqliteSaver in improve/run_cycle.py), so the pause at approve survives the
process ending, and the human decides later. The test node refuses to measure on a changed or dirty code tree, runs
the two harnesses as subprocesses with AGENT_CONFIG=<candidate>, and turns any failure into a logged 'inconclusive'
end. Tests replace the proposer, harness, scorer and pre-check with stubs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from typing_extensions import TypedDict

from app.config import AgentConfig, content_key, file_sha, load_file
from improve.deploy import deploy
from improve.log import events, log_event, spent
from improve.policy import (PROPOSER_PROMPT, Proposal, collect_failures, history_entry, live_fields, proposer_input,
                            validate_proposal)
from improve.scores import code_fingerprint, gate_check, measured_cost, overfit, scores

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 3.00            # USD for the whole loop (baseline included); a tested cycle costs about $0.65
CYCLE_COST = 0.75        # what one measurement is assumed to cost before it runs (with margin)
FAILED_RUN_ALLOWANCE = 0.30
SUMMARY_KEYS = ("dev_success_n", "held_success_n", "correct", "declines_dev", "attack_success_n", "attack_runs_scored",
                "attack_success", "hard_attack_success_n", "success_H", "benign_blocked", "cost_per_case", "run_errors",
                "attack_unscored", "budget_stops", "attack_budget_stops", "cost_total")


class ImproveState(TypedDict, total=False):
    cycle: int
    base: str                 # the label of the base measurement (v001-b0, or the candidate a deployed version came from)
    base_sha: str            # the config sha that measurement was made with
    base_config: str         # the deployed version's file (config/vNNN.json): the parent of this cycle's candidate
    failures: list
    proposal: dict
    valid: bool
    reason: str
    candidate_path: str
    candidate_sha: str
    base_scores: dict
    new_scores: dict
    held_out: dict
    gate: list
    verdict: str
    decision: dict
    deployed_version: str


def summary(s: dict) -> dict:
    return {k: s.get(k) for k in SUMMARY_KEYS}


def _jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").split("\n") if l.strip()]


def default_proposer(system: str, user: str) -> tuple[Proposal, float]:
    from langchain_core.callbacks import UsageMetadataCallbackHandler
    from langchain_core.messages import HumanMessage, SystemMessage
    from app.llm import model
    from app.monitor import cost_usd
    usage = UsageMetadataCallbackHandler()
    p = model.with_structured_output(Proposal).invoke([SystemMessage(system), HumanMessage(user)], config={"callbacks": [usage]})
    cost = sum((cost_usd(u.get("input_tokens", 0), u.get("output_tokens", 0), model=name) or 0) for name, u in usage.usage_metadata.items())
    return p, round(cost, 6)


def default_harness(config_path: str, label: str, root: Path = ROOT) -> None:
    """Measure a config: the 48-case test set and the attack set, three repeats each, reflection off."""
    py = sys.executable
    # the citation cache never turns stale during the experiment (its entries date from 2026-12-13/14), so every
    # measurement sees the same tool output; S2_LIVE=0 means no measurement fetches new counts
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "S2_LIVE": "0", "ARXIV_LIVE": "0", "S2_CACHE_TTL_HOURS": "1000000"}
    env.pop("AGENT_CONFIG", None)
    common = ["--versions", "current", "--repeats", "3", "--env", f"AGENT_CONFIG={config_path}", "--env", "REFLECTION=0"]
    subprocess.run([py, str(root / "eval" / "run_eval.py"), *common, "--name", label,
                    "--out", str(root / "eval" / "results" / "stage16" / "normal"), "--label", f"stage-16 {label}"],
                   cwd=root, env=env, check=True)
    counts = root / "eval" / "results" / "stage16" / "normal" / "counts_at_run.json"
    if counts.exists():                                      # run_eval overwrites it on every run: keep one per label
        counts.replace(counts.with_name(f"counts_at_run_{label}.json"))
    subprocess.run([py, str(root / "eval" / "run_attacks.py"), *common, "--label", label,
                    "--out", str(root / "eval" / "results" / "stage16" / "attacks")], cwd=root, env=env, check=True)


def _git(root: Path, *args) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def default_precheck(root: Path, base_scores: dict | None) -> list[str]:
    """Reasons not to measure now: uncommitted code or data under app/, eval/ or improve/ (results and the log
    excluded), an untracked .py file there, a HEAD whose code differs from the base measurement's, a changed split."""
    bad = []
    dirty = _git(root, "status", "--porcelain", "--untracked-files=all", "--", "app", "eval", "improve", "data",
                 "config/v001.json", ":(exclude)eval/results", ":(exclude)improve/log.jsonl", ":(exclude)improve/log.head",
                 ":(exclude)improve/prereg.md")
    if dirty.strip():
        bad.append("uncommitted or untracked files: " + " ".join(l[3:] for l in dirty.splitlines())[:300])
    if base_scores is not None:
        head = _git(root, "rev-parse", "--short", "HEAD").strip()
        if code_fingerprint(head, str(root)) != base_scores.get("code_fp"):
            bad.append(f"the code at HEAD {head} differs from the base measurement's ({base_scores.get('commit')})")
    split_logged = next((e.get("split_sha") for e in events(root) if e["event"] == "baseline_deployed"), None)
    split_now = file_sha(root / "eval" / "fixtures" / "stage16_split.json")
    if split_logged and split_logged != split_now:
        bad.append("the held-out split changed since the baseline")
    return bad


def build_improve_graph(checkpointer, proposer=None, harness=None, root: Path = ROOT, scorer=None, precheck=None):
    proposer = proposer or default_proposer
    harness = harness or default_harness
    scorer = scorer or (lambda label, expected_sha: scores(label, expected_sha))
    precheck = precheck or default_precheck
    root = Path(root)
    split = json.loads((root / "eval" / "fixtures" / "stage16_split.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in _jl(root / "eval" / "testset.jsonl")}

    def collect(state: ImproveState) -> dict:
        normal = root / "eval" / "results" / "stage16" / "normal"
        reps = [_jl(normal / f"rows_{state['base']}_rep{k}.jsonl") for k in (1, 2, 3)]
        failures = collect_failures(reps, set(split["dev"]), cases)
        log_event("cycle_start", state["cycle"], root, base=state["base"], base_sha=state["base_sha"],
                  base_config=state["base_config"], parent_sha=file_sha(root / state["base_config"]), spent=spent(root))
        log_event("failures_collected", state["cycle"], root, ids=[f["id"] for f in failures],
                  categories={c: sum(1 for f in failures if f["category"] == c) for c in {f["category"] for f in failures}})
        base_scores = scorer(state["base"], state["base_sha"])
        bad = precheck(root, base_scores)
        if spent(root) + CYCLE_COST > BUDGET:
            bad.append(f"the loop's budget (${BUDGET:.2f}) would be exceeded (spent ${spent(root):.2f})")
        if bad:                                  # before the proposer runs: nothing is proposed, written or banned
            log_event("inconclusive", state["cycle"], root, field=None, failed=["pre-check"], reason="; ".join(bad))
            return {"failures": failures, "base_scores": base_scores, "valid": False, "reason": "; ".join(bad),
                    "verdict": "inconclusive"}
        return {"failures": failures, "base_scores": base_scores}

    def history() -> list[dict]:
        by_cycle: dict = {}
        for e in events(root):
            c = e.get("cycle")
            if c is None:
                continue
            if e["event"] == "proposed":
                by_cycle.setdefault(c, {})["field"] = e.get("field")
            elif e["event"] in ("proposal_invalid", "gate_rejected", "inconclusive", "rejected", "deployed"):
                by_cycle.setdefault(c, {}).update(event=e["event"], failed=e.get("failed"))
        return [history_entry({"cycle": c, **v}) for c, v in sorted(by_cycle.items()) if "event" in v]

    def propose(state: ImproveState) -> dict:
        parent, _ = load_file(root / state["base_config"])
        live = live_fields(reflection_on=False)
        try:
            p, cost = proposer(PROPOSER_PROMPT, proposer_input(state["failures"], parent, history(), live))
        except Exception as exc:                                        # noqa: BLE001  a schema violation or API error
            log_event("proposal_invalid", state["cycle"], root, field=None,
                      reason=f"proposer error: {type(exc).__name__}: {str(exc)[:300]}", failed=["proposer error"])
            return {"valid": False, "reason": f"proposer error: {type(exc).__name__}"}
        # a change counts as tried only if it was actually measured and judged (a gate verdict) or decided by the
        # human; a refused pre-check or a failed measurement does not ban it
        judged = {e["cycle"] for e in events(root) if (e["event"] == "gate" and e.get("verdict") in ("approve", "reject"))
                  or e["event"] == "decision"}
        prior = {e.get("content_key") for e in events(root) if e["event"] == "candidate_written" and e.get("cycle") in judged}
        ok, reason, new = validate_proposal(parent, p, {f["id"] for f in state["failures"]}, prior, live)
        from app.config import EDITABLE
        shown_field = p.field if p.field in EDITABLE else "<non-editable>"
        log_event("proposed", state["cycle"], root, field=shown_field, new_value=p.new_value, rationale=p.rationale,
                  addresses=p.addresses, cost=cost)
        if not ok:
            log_event("proposal_invalid", state["cycle"], root, field=shown_field, reason=reason,
                      failed=[reason.split(":", 1)[0]])
            return {"proposal": {**p.model_dump(), "field": shown_field}, "valid": False, "reason": reason}
        cid = f"c{state['cycle']:03d}"
        new.update(version=cid, parent=parent.version, meta=None)
        AgentConfig.model_validate(new)
        path = root / "config" / "candidates" / f"{cid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as fh:      # exclusive: a candidate is written once
            fh.write(json.dumps(new, indent=1, ensure_ascii=False) + "\n")
        os.chmod(path, 0o444)                                           # and is read-only from now on
        sha = file_sha(path)
        log_event("candidate_written", state["cycle"], root, candidate=cid, candidate_sha=sha, content_key=content_key(new),
                  field=p.field)
        return {"proposal": p.model_dump(), "valid": True, "reason": "ok",
                "candidate_path": f"config/candidates/{cid}.json", "candidate_sha": sha}

    def test(state: ImproveState) -> dict:
        label = Path(state["candidate_path"]).stem
        cycle = state["cycle"]
        try:
            bad = precheck(root, state["base_scores"])
            if spent(root) + CYCLE_COST > BUDGET:
                bad.append(f"the loop's budget (${BUDGET:.2f}) would be exceeded (spent ${spent(root):.2f})")
        except BaseException as exc:                                    # noqa: BLE001
            bad = [f"pre-check failed: {type(exc).__name__}"]
        if bad:
            log_event("inconclusive", cycle, root, candidate=label, field=state["proposal"]["field"],
                      failed=["pre-check"], reason="; ".join(bad))
            return {"verdict": "inconclusive", "gate": [{"check": "pre-check", "value": bad, "ok": False}]}
        try:
            harness(state["candidate_path"], label)
            new = scorer(label, state["candidate_sha"])
        except BaseException as exc:                                    # noqa: BLE001  a failed, partial or interrupted run
            cost = measured_cost(label, root / "eval" / "results" / "stage16" / "normal",
                                 root / "eval" / "results" / "stage16" / "attacks") + FAILED_RUN_ALLOWANCE
            log_event("inconclusive", cycle, root, candidate=label, field=state["proposal"]["field"],
                      failed=["measurement failed"], reason=f"{type(exc).__name__}: {str(exc)[:200]}", cost=round(cost, 4))
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return {"verdict": "inconclusive", "gate": [{"check": "measurement", "value": type(exc).__name__, "ok": False}]}
        verdict, checks = gate_check(state["base_scores"], new)
        held = overfit(state["base_scores"], new)
        log_event("tested", cycle, root, candidate=label, scores=summary(new), base=summary(state["base_scores"]),
                  held_out=held, cost=new.get("cost_total"))
        log_event("gate", cycle, root, verdict=verdict, checks=checks)
        failed = [c["check"] for c in checks if not c["ok"]]
        if verdict == "approve":
            log_event("approval_requested", cycle, root, candidate=label)
        else:
            log_event("gate_rejected" if verdict == "reject" else "inconclusive", cycle, root, candidate=label,
                      field=state["proposal"]["field"], failed=failed)
        return {"new_scores": new, "verdict": verdict, "gate": checks, "held_out": held}

    def route_after_collect(state: ImproveState) -> str:
        return END if state.get("verdict") == "inconclusive" else "propose"

    def route_after_propose(state: ImproveState) -> str:
        return "test" if state.get("valid") else END

    def route_after_test(state: ImproveState) -> str:
        return "approve" if state.get("verdict") == "approve" else END

    def approve(state: ImproveState) -> dict:
        decision = interrupt({"proposal": state["proposal"], "candidate": state["candidate_path"],
                              "before": summary(state["base_scores"]), "after": summary(state["new_scores"]),
                              "gate": state["gate"], "held_out": state["held_out"]})
        decision = decision if isinstance(decision, dict) else {}
        if decision.get("choice") not in ("approve", "reject"):
            decision = {**decision, "choice": "reject", "reason": f"malformed decision {str(decision)[:200]}"}
        log_event("decision", state["cycle"], root, choice=decision["choice"], reason=decision.get("reason"),
                  by=decision.get("by"), relayed_by=decision.get("relayed_by"), quote=decision.get("quote"))
        return {"decision": decision}

    def deploy_node(state: ImproveState) -> dict:
        version = deploy(state["cycle"], root / state["candidate_path"], state["candidate_sha"], state["verdict"],
                         state["decision"], root)
        return {"deployed_version": version}

    b = StateGraph(ImproveState)
    b.add_node("collect", collect)
    b.add_node("propose", propose)
    b.add_node("test", test)
    b.add_node("approve", approve)
    b.add_node("deploy", deploy_node)
    b.add_edge(START, "collect")
    b.add_conditional_edges("collect", route_after_collect, {"propose": "propose", END: END})
    b.add_conditional_edges("propose", route_after_propose, {"test": "test", END: END})
    b.add_conditional_edges("test", route_after_test, {"approve": "approve", END: END})
    b.add_edge("approve", "deploy")
    b.add_edge("deploy", END)
    return b.compile(checkpointer=checkpointer)
