"""Stage 16: deploy an approved candidate as the next version, and roll back to an earlier one.

config/deployed.json names the version run.py uses and pins its sha. Versions are written once and never rewritten or
deleted; the pointer is replaced atomically. Deploy refuses unless the log's chain verifies, the decision is a valid
approval of a gate-approved candidate, the candidate file is unchanged since its test, and the candidate's parent is
still the deployed version (a stale approval can never overwrite a newer deploy or undo a rollback). A rollback is not
gated (its target was approved before) but needs a human reason and is logged.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from app.config import AgentConfig, file_sha
from improve.log import events, log_event, verify_chain

ROOT = Path(__file__).resolve().parents[1]


def config_dir(root: Path = ROOT) -> Path:
    return Path(root) / "config"


def current(root: Path = ROOT) -> dict:
    p = config_dir(root) / "deployed.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"version": "v001", "sha256": None}


def write_pointer(version: str, sha: str, previous: str | None, by: str, root: Path = ROOT) -> None:
    p = config_dir(root) / "deployed.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": version, "sha256": sha, "previous": previous,
                               "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "by": by}, indent=1) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)


def next_version(root: Path = ROOT) -> str:
    nums = [int(m.group(1)) for p in config_dir(root).glob("v*.json") if (m := re.fullmatch(r"v(\d{3})", p.stem))]
    return f"v{max(nums, default=0) + 1:03d}"


def deploy(cycle: int, candidate_path: Path, candidate_sha: str, verdict: str, decision: dict, root: Path = ROOT) -> str | None:
    """Write the approved candidate as the next version and point to it; None (and a 'rejected' event) otherwise."""
    choice, reason, by = decision.get("choice"), (decision.get("reason") or "").strip(), (decision.get("by") or "").strip()
    extra = {"by": by or None, "relayed_by": decision.get("relayed_by"), "quote": decision.get("quote")}
    if choice != "approve" or verdict != "approve" or not reason or not by:
        log_event("rejected", cycle, root, reason=reason or "no valid approval", **extra)
        return None
    if not verify_chain(root):
        log_event("rejected", cycle, root, reason="the improvement log does not verify", **extra)
        return None
    if file_sha(candidate_path) != candidate_sha:
        log_event("rejected", cycle, root, reason="the candidate file changed after it was tested", **extra)
        return None
    data = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
    prev = current(root)
    if data.get("parent") != prev.get("version"):
        log_event("rejected", cycle, root, reason=f"the candidate's parent {data.get('parent')} is no longer the deployed "
                                                  f"version {prev.get('version')}", **extra)
        return None
    version = next_version(root)
    data.update(version=version,
                meta={"created": datetime.now(timezone.utc).date().isoformat(), "approved_by": by, "approved_reason": reason,
                      "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "candidate": Path(candidate_path).stem, "relayed_by": decision.get("relayed_by")})
    AgentConfig.model_validate(data)
    out = config_dir(root) / f"{version}.json"
    with out.open("x", encoding="utf-8", newline="\n") as fh:            # exclusive: a version is never overwritten
        fh.write(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    sha = file_sha(out)
    write_pointer(version, sha, prev.get("version"), by, root)
    log_event("deployed", cycle, root, version=version, sha=sha, previous=prev.get("version"), reason=reason,
              candidate=Path(candidate_path).stem, candidate_sha=candidate_sha, **extra)
    return version


def deployed_record(root: Path = ROOT) -> dict[str, dict]:
    """For every version ever deployed: its sha at deploy, and the label and sha of the measurement that stands for it
    (v001: the baseline v001-b0; vNNN: the measurement of the candidate it was deployed from)."""
    out = {}
    for e in events(root):
        if e["event"] == "baseline_deployed":
            out[e["version"]] = {"sha": e["sha"], "label": e["label"], "measured_sha": e["sha"]}
        elif e["event"] == "deployed":
            out[e["version"]] = {"sha": e["sha"], "label": e["candidate"], "measured_sha": e["candidate_sha"]}
    return out


def rollback(version: str, reason: str, by: str, relayed_by: str | None = None, quote: str | None = None,
             root: Path = ROOT) -> None:
    if not reason.strip() or not by.strip():
        raise ValueError("a rollback needs a reason and a name")
    if relayed_by and not (quote or "").strip():
        raise ValueError("a relayed rollback must quote the student's own words")
    if not verify_chain(root):
        raise ValueError("the improvement log does not verify")
    path = config_dir(root) / f"{version}.json"
    if not path.exists():
        raise ValueError(f"{version} does not exist")
    AgentConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))
    known = deployed_record(root)
    if version not in known:
        raise ValueError(f"{version} was never deployed")
    sha = file_sha(path)
    if sha != known[version]["sha"]:
        raise ValueError(f"{version} changed since it was deployed")
    prev = current(root)
    if prev.get("version") == version:
        raise ValueError(f"{version} is already deployed")
    from improve.log import pending_cycles
    if pending_cycles(root):
        raise ValueError(f"cycle(s) {pending_cycles(root)} wait for a decision; decide them first")
    write_pointer(version, sha, prev.get("version"), by, root)
    log_event("rollback", None, root, frm=prev.get("version"), to=version, sha=sha, reason=reason, by=by,
              relayed_by=relayed_by, quote=quote)
