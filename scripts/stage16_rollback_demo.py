"""Stage 16: an offline demonstration of deploy and rollback(version) on an isolated copy of the project state.

The three real improvement cycles all ended at the gate (gate_rejected), so no version after v001 was ever deployed and
rollback was only exercised by tests/test_stage16.py. This script shows the same code paths end to end WITHOUT touching
the real config/, improve/log.jsonl or improve/log.head:

  1. copy config/v001.json, config/deployed.json, improve/log.jsonl and improve/log.head into a temporary directory;
  2. show that the copy's deployed version is v001;
  3. write a stub candidate that changes one editable field (prompts.agent_guidance gets one marked sentence). It is a
     demonstration only and was never measured; the stub approval below is labelled as a demonstration, not a human
     decision. It is deployed through the real improve.deploy.deploy(), which writes v002 and moves the pointer;
  4. show that load_deployed() (the function run.py uses) and the composed prompt now give v002;
  5. call the real improve.deploy.rollback("v001", reason, ...);
  6. show that v001 is deployed again, that the composed prompt equals v001's, and that the copy's hash-chained log
     verifies, listing the deploy and rollback events.

No model is called: OPENAI_API_KEY is forced to a dummy value and every network connection raises. The transcript is
written to eval/results/stage16/rollback_demo/transcript.txt and the copy's log (log.jsonl, log.head) next to it.

    python scripts/stage16_rollback_demo.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------- no model calls, no network
os.environ["OPENAI_API_KEY"] = "sk-dummy"          # load_dotenv() does not override a variable that is already set
_BLOCKED: list[str] = []


def _no_network(*args, **kwargs):
    _BLOCKED.append(repr(args[:2]))
    raise RuntimeError("network access is disabled in the offline rollback demonstration")


socket.socket.connect = _no_network                 # type: ignore[assignment]
socket.create_connection = _no_network              # type: ignore[assignment]

from app import config as agent_config, nodes       # noqa: E402
from improve import deploy as dep, log as ilog      # noqa: E402

assert os.environ["OPENAI_API_KEY"] == "sk-dummy", "a real key was loaded; this demonstration must not need one"

OUT = ROOT / "eval" / "results" / "stage16" / "rollback_demo"
REAL = ["config/deployed.json", "config/v001.json", "improve/log.jsonl", "improve/log.head"]
FIELD = "prompts.agent_guidance"
MARK = (" DEMONSTRATION ONLY (offline Stage 16 rollback demo, never measured): this sentence exists only in the demo "
        "version v002.")
DEMO_BY = "DEMO STUB (offline rollback demonstration; not a human decision)"

_buf = io.StringIO()


def say(*parts) -> None:
    text = " ".join(str(p) for p in parts)
    print(text)
    _buf.write(text + "\n")


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def real_state() -> dict:
    state = {rel: sha_file(ROOT / rel) for rel in REAL}
    state["config/ listing"] = sorted(str(p.relative_to(ROOT / "config")).replace("\\", "/")
                                      for p in (ROOT / "config").rglob("*") if p.is_file())
    return state


def show_deployed(root: Path, step: str) -> tuple:
    """The pointer, and what load_deployed() (run.py's loader) returns, pointed at the copy."""
    ptr = dep.current(root)
    agent_config.CONFIG_DIR = root / "config"
    agent_config.DEPLOYED = root / "config" / "deployed.json"
    try:
        cfg, sha, path = agent_config.load_deployed()
    finally:
        agent_config.CONFIG_DIR, agent_config.DEPLOYED = REAL_CONFIG_DIR, REAL_DEPLOYED
    say(f"[{step}] deployed.json -> version={ptr['version']} previous={ptr.get('previous')} by={ptr.get('by')!r}")
    say(f"[{step}] load_deployed() -> {path} (version {cfg.version}, sha {sha[:12]}...)")
    return ptr, cfg, sha


REAL_CONFIG_DIR, REAL_DEPLOYED = agent_config.CONFIG_DIR, agent_config.DEPLOYED


def main() -> None:
    before = real_state()
    tmp = Path(tempfile.mkdtemp(prefix="stage16_rollback_demo_"))
    try:
        for rel in REAL:
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, tmp / rel)
        say("Stage 16 rollback demonstration (offline, isolated copy; no model calls)")
        say("=" * 100)
        say("Working copy: a temporary directory holding copies of", ", ".join(REAL))
        say("The real files are not written; their sha256 is checked before and after.")
        say(f"OPENAI_API_KEY in this process: {os.environ['OPENAI_API_KEY']!r}; network connections raise.")
        say(f"Copied log: {len(ilog.events(tmp))} lines, chain verifies: {ilog.verify_chain(tmp)}, "
            f"pending cycles: {ilog.pending_cycles(tmp)}")
        n_hist = len(ilog.events(tmp))
        v001_prompts = nodes.compose(agent_config.V001)

        # (a) the starting point
        say("\n(a) Starting state")
        _, cfg_a, sha_a = show_deployed(tmp, "a")
        assert cfg_a.version == "v001" and cfg_a == agent_config.V001 and sha_a == agent_config.V001_SHA
        assert nodes.compose(cfg_a) == v001_prompts
        say("[a] the composed prompts equal v001's: True")

        # (b) a stub candidate, a labelled stub approval, the real deploy()
        say("\n(b) Stub candidate and deploy through improve.deploy.deploy()")
        data = json.loads((tmp / "config" / "v001.json").read_text(encoding="utf-8"))
        data.update(version="c900", parent="v001", meta=None)
        data["prompts"]["agent_guidance"] = data["prompts"]["agent_guidance"] + MARK
        agent_config.AgentConfig.model_validate(data)
        cand = tmp / "config" / "candidates" / "c900.json"
        cand.parent.mkdir(parents=True, exist_ok=True)
        cand.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
        cand_sha = agent_config.file_sha(cand)
        changed = [f for f in agent_config.EDITABLE
                   if agent_config.get_path(data, f) != agent_config.get_path(agent_config.V001, f)]
        say(f"[b] candidate c900 (demonstration only, never measured), parent v001, changed fields: {changed}")
        say(f"[b] added text: {MARK.strip()!r}")
        assert changed == [FIELD]
        ilog.log_event("demo_note", None, tmp, note="offline rollback demonstration in an isolated copy: the next "
                       "deploy uses a stub candidate that was never measured and a stub approval that is not a human "
                       "decision")
        decision = {"choice": "approve", "by": DEMO_BY,
                    "reason": "DEMONSTRATION ONLY: stub approval so that deploy and rollback can be shown offline; "
                              "the candidate was never measured"}
        say(f"[b] stub approval: by={decision['by']!r}")
        say(f"[b]                reason={decision['reason']!r}")
        version = dep.deploy(None, cand, cand_sha, "approve", decision, root=tmp)
        say(f"[b] deploy() returned: {version}")
        assert version == "v002"

        # (c) v002 is deployed and the prompt reflects it
        say("\n(c) After deploy")
        ptr_c, cfg_c, sha_c = show_deployed(tmp, "c")
        assert ptr_c["version"] == "v002" and cfg_c.version == "v002" and cfg_c.parent == "v001"
        say(f"[c] v002 meta: approved_by={cfg_c.meta.approved_by!r}, candidate={cfg_c.meta.candidate!r}")
        p_c = nodes.compose(cfg_c)
        diff = [k for k in p_c if p_c[k] != v001_prompts[k]]
        say(f"[c] composed prompts that differ from v001: {diff}")
        assert diff == ["agent"] and MARK.strip() in p_c["agent"] and MARK.strip() not in v001_prompts["agent"]
        say(f"[c] the agent prompt contains the demonstration sentence: {MARK.strip() in p_c['agent']}")
        say(f"[c] agent prompt length: v001 {len(v001_prompts['agent'])} chars, v002 {len(p_c['agent'])} chars")
        say(f"[c] the fixed parts are still composed around it (action rules, data rule): "
            f"{nodes.FIXED_PARTS['action_rules'] in p_c['agent'] and p_c['agent'].endswith(nodes.DATA_RULE)}")

        # (d) the real rollback
        say("\n(d) improve.deploy.rollback('v001', reason, by)")
        reason = "demonstration: restore v001 after the stub v002 (offline Stage 16 rollback demo)"
        dep.rollback("v001", reason, DEMO_BY, root=tmp)
        say(f"[d] rollback('v001') done; reason={reason!r}")

        # (e) v001 again, same prompt, log verifies
        say("\n(e) After rollback")
        ptr_e, cfg_e, sha_e = show_deployed(tmp, "e")
        assert ptr_e["version"] == "v001" and ptr_e["previous"] == "v002"
        assert cfg_e == agent_config.V001 and sha_e == agent_config.V001_SHA
        p_e = nodes.compose(cfg_e)
        assert p_e == v001_prompts
        say(f"[e] the composed prompts equal v001's: {p_e == v001_prompts}; sha equals v001's: {sha_e == agent_config.V001_SHA}")
        say(f"[e] config/v002.json is kept (versions are never deleted): {(tmp / 'config' / 'v002.json').exists()}")
        try:
            dep.rollback("v001", "again", DEMO_BY, root=tmp)
            say("[e] a second rollback to v001 was accepted (unexpected)")
            raise SystemExit(1)
        except ValueError as exc:
            say(f"[e] a second rollback to v001 is refused: {exc}")
        ok = ilog.verify_chain(tmp)
        say(f"[e] hash-chained log verifies: {ok}")
        assert ok
        evs = ilog.events(tmp)
        say(f"[e] log lines 1-{n_hist} are the copied real log (historical: baseline and three gate-rejected cycles); "
            f"lines {n_hist + 1}-{len(evs)} were written by this demonstration in the copy only:")
        for e in evs[n_hist:]:
            info = {k: e.get(k) for k in ("version", "previous", "frm", "to", "by", "reason", "note") if e.get(k)}
            say(f"     seq {e['seq']:>2}  {e['event']:<9}  " + json.dumps(info, ensure_ascii=True))
        assert [e["event"] for e in evs[n_hist:]] == ["demo_note", "deployed", "rollback"]

        # the real project state is unchanged
        after = real_state()
        say("\nReal project files (sha256 before vs after):")
        for k in REAL:
            say(f"  {k}: unchanged={before[k] == after[k]}")
        say(f"  config/ file listing unchanged: {before['config/ listing'] == after['config/ listing']}")
        assert before == after, "the real project state changed"
        say(f"Network connections attempted: {len(_BLOCKED)}")
        assert not _BLOCKED

        OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp / "improve" / "log.jsonl", OUT / "log.jsonl")
        shutil.copy2(tmp / "improve" / "log.head", OUT / "log.head")
        say("\nSaved: eval/results/stage16/rollback_demo/transcript.txt, log.jsonl and log.head (the copy's log).")
        say("RESULT: deploy v001 -> v002 (stub, never measured) and rollback v002 -> v001 shown; all checks passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    (OUT / "transcript.txt").write_text(_buf.getvalue(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
