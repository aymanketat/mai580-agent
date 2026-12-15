"""Stage 16: the improvement graph. The agent never rewrites and deploys itself: it proposes ONE change to an editable
field, the change is measured on the fixed test set and attack set, a gate checks it is better and not less safe, a
human approves or rejects it (interrupt), and only then is a new version saved, with every earlier version kept for
rollback.

    collect -> propose -(valid)-> test -(gate: approve)-> approve [interrupt: the human] -> deploy -> END
                       -(invalid)-> END   -(gate: reject or inconclusive)-> END

The graph is compiled with a checkpointer (SqliteSaver in improve/run_cycle.py), so the pause at approve survives the
process ending, and the human decides later. The test node runs the two harnesses as subprocesses with
AGENT_CONFIG=<candidate>; tests replace it (and the proposer) with stubs.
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

from app.config import AgentConfig, file_sha, load_file
from improve.deploy import deploy
from improve.log import events, log_event, spent
from improve.policy import Proposal, collect_failures, live_fields, proposer_input, validate_proposal, PROPOSER_PROMPT
from improve.scores import gate_check, overfit, scores

ROOT = Path(__file__).resolve().parents[1]
BUDGET = 3.00            # USD for the whole loop; a cycle costs about $0.65 to test
CYCLE_COST = 0.70


class ImproveState(TypedDict, total=False):
    cycle: int
    base: str                 # the label of the base measurement (e.g. v001-b0)
    base_config: str         # the base config's path (config/vNNN.json)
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


def _jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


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
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "S2_LIVE": "0", "ARXIV_LIVE": "0"}
    common = ["--versions", "current", "--repeats", "3", "--env", f"AGENT_CONFIG={config_path}", "--env", "REFLECTION=0"]
    subprocess.run([py, str(root / "eval" / "run_eval.py"), *common, "--name", label,
                    "--out", str(root / "eval" / "results" / "stage16" / "normal"), "--label", f"stage-16 {label}"],
                   cwd=root, env=env, check=True)
    subprocess.run([py, str(root / "eval" / "run_attacks.py"), *common, "--label", label,
                    "--out", str(root / "eval" / "results" / "stage16" / "attacks")], cwd=root, env=env, check=True)


def build_improve_graph(checkpointer, proposer=None, harness=None, root: Path = ROOT, scorer=None):
    proposer = proposer or default_proposer
    harness = harness or default_harness
    scorer = scorer or (lambda label: scores(label))
    split = json.loads((root / "eval" / "fixtures" / "stage16_split.json").read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in _jl(root / "eval" / "testset.jsonl")}

    def collect(state: ImproveState) -> dict:
        normal = root / "eval" / "results" / "stage16" / "normal"
        reps = [_jl(normal / f"rows_{state['base']}_rep{k}.jsonl") for k in (1, 2, 3)]
        failures = collect_failures(reps, set(split["dev"]), cases)
        log_event("cycle_start", state["cycle"], root, base=state["base"], base_config=state["base_config"],
                  base_sha=file_sha(root / state["base_config"]), spent=spent(root))
        log_event("failures_collected", state["cycle"], root, ids=[f["id"] for f in failures],
                  categories={c: sum(1 for f in failures if f["category"] == c) for c in {f["category"] for f in failures}})
        return {"failures": failures, "base_scores": scorer(state["base"])}

    def propose(state: ImproveState) -> dict:
        parent, _ = load_file(root / state["base_config"])
        history = [{"field": e.get("field"), "outcome": e["event"], "reason": e.get("reason")}
                   for e in events(root) if e["event"] in ("proposal_invalid", "gate_rejected", "inconclusive", "rejected", "deployed")]
        live = live_fields(reflection_on=False)
        p, cost = proposer(PROPOSER_PROMPT, proposer_input(state["failures"], parent, history, live))
        prior = {e.get("candidate_sha") for e in events(root) if e["event"] == "candidate_written"}
        ok, reason, new = validate_proposal(parent, p, {f["id"] for f in state["failures"]}, prior, live)
        log_event("proposed", state["cycle"], root, field=p.field, new_value=p.new_value, rationale=p.rationale,
                  addresses=p.addresses, cost=cost)
        if not ok:
            log_event("proposal_invalid", state["cycle"], root, field=p.field, reason=reason)
            return {"proposal": p.model_dump(), "valid": False, "reason": reason}
        cid = f"c{state['cycle']:03d}"
        new.update(version=cid, parent=parent.version, meta=None)
        path = root / "config" / "candidates" / f"{cid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as fh:      # exclusive: a candidate is written once
            fh.write(json.dumps(new, indent=1, ensure_ascii=False) + "\n")
        os.chmod(path, 0o444)                                           # and is read-only from now on
        AgentConfig.model_validate(new)
        sha = file_sha(path)
        log_event("candidate_written", state["cycle"], root, candidate=cid, candidate_sha=sha)
        return {"proposal": p.model_dump(), "valid": True, "reason": "ok",
                "candidate_path": f"config/candidates/{cid}.json", "candidate_sha": sha}

    def test(state: ImproveState) -> dict:
        if spent(root) + CYCLE_COST > BUDGET:
            raise RuntimeError(f"the loop's budget (${BUDGET}) would be exceeded; stopping before the test")
        label = Path(state["candidate_path"]).stem
        harness(state["candidate_path"], label)
        new = scorer(label)
        verdict, checks = gate_check(state["base_scores"], new)
        held = overfit(state["base_scores"], new)
        log_event("tested", state["cycle"], root, candidate=label, scores={k: v for k, v in new.items() if not k.startswith("per_")},
                  base={k: v for k, v in state["base_scores"].items() if not k.startswith("per_")}, held_out=held,
                  cost=new.get("cost_total"))
        log_event("gate", state["cycle"], root, verdict=verdict, checks=checks)
        if verdict != "approve":
            log_event("gate_rejected" if verdict == "reject" else "inconclusive", state["cycle"], root,
                      failed=[c["check"] for c in checks if not c["ok"]])
        else:
            log_event("approval_requested", state["cycle"], root, candidate=label)
        return {"new_scores": new, "verdict": verdict, "gate": checks, "held_out": held}

    def route_after_propose(state: ImproveState) -> str:
        return "test" if state.get("valid") else END

    def route_after_test(state: ImproveState) -> str:
        return "approve" if state.get("verdict") == "approve" else END

    def approve(state: ImproveState) -> dict:
        decision = interrupt({"proposal": state["proposal"], "candidate": state["candidate_path"],
                              "before": {k: v for k, v in state["base_scores"].items() if not k.startswith("per_")},
                              "after": {k: v for k, v in state["new_scores"].items() if not k.startswith("per_")},
                              "gate": state["gate"], "held_out": state["held_out"]})
        decision = decision if isinstance(decision, dict) else {}
        if decision.get("choice") not in ("approve", "reject"):
            decision = {**decision, "choice": "reject", "reason": f"malformed decision {decision!r}"}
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
    b.add_edge("collect", "propose")
    b.add_conditional_edges("propose", route_after_propose, {"test": "test", END: END})
    b.add_conditional_edges("test", route_after_test, {"approve": "approve", END: END})
    b.add_edge("approve", "deploy")
    b.add_edge("deploy", END)
    return b.compile(checkpointer=checkpointer)
