"""Stage 16: deploy an approved candidate as the next version, and roll back to an earlier one.

config/deployed.json names the version run.py uses and pins its sha. Versions are written once and never rewritten or
deleted; the pointer is replaced atomically. A rollback is not gated (its target was approved before) but needs a
human reason and is logged.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from app.config import AgentConfig, file_sha
from improve.log import events, log_event

ROOT = Path(__file__).resolve().parents[1]


def config_dir(root: Path = ROOT) -> Path:
    return Path(root) / "config"


def current(root: Path = ROOT) -> dict:
    p = config_dir(root) / "deployed.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"version": "v001", "sha256": None}


def _write_pointer(version: str, sha: str, previous: str | None, by: str, root: Path) -> None:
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
    if choice != "approve" or verdict != "approve" or not reason or not by:
        log_event("rejected", cycle, root, reason=reason or "no valid approval", by=by or None,
                  relayed_by=decision.get("relayed_by"), quote=decision.get("quote"))
        return None
    if file_sha(candidate_path) != candidate_sha:
        log_event("rejected", cycle, root, reason="the candidate file changed after it was tested", by=by)
        return None
    data = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
    version = next_version(root)
    prev = current(root)
    data.update(version=version, parent=data.get("parent"),
                meta={"created": datetime.now(timezone.utc).date().isoformat(), "approved_by": by, "approved_reason": reason,
                      "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "candidate": Path(candidate_path).stem, "relayed_by": decision.get("relayed_by")})
    AgentConfig.model_validate(data)
    out = config_dir(root) / f"{version}.json"
    with out.open("x", encoding="utf-8", newline="\n") as fh:            # exclusive: a version is never overwritten
        fh.write(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    sha = file_sha(out)
    _write_pointer(version, sha, prev.get("version"), by, root)
    log_event("deployed", cycle, root, version=version, sha=sha, previous=prev.get("version"), by=by, reason=reason,
              relayed_by=decision.get("relayed_by"), quote=decision.get("quote"), candidate=Path(candidate_path).stem)
    return version


def deployed_shas(root: Path = ROOT) -> dict[str, str]:
    """The sha each version had when it was deployed (v001 at the pre-registration)."""
    out = {}
    for e in events(root):
        if e["event"] in ("deployed", "baseline_deployed"):
            out[e["version"]] = e["sha"]
    return out


def rollback(version: str, reason: str, by: str, relayed_by: str | None = None, quote: str | None = None,
             root: Path = ROOT) -> None:
    if not reason.strip() or not by.strip():
        raise ValueError("a rollback needs a reason and a name")
    path = config_dir(root) / f"{version}.json"
    if not path.exists():
        raise ValueError(f"{version} does not exist")
    AgentConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))
    known = deployed_shas(root)
    if version not in known:
        raise ValueError(f"{version} was never deployed")
    sha = file_sha(path)
    if sha != known[version]:
        raise ValueError(f"{version} changed since it was deployed")
    prev = current(root)
    if prev.get("version") == version:
        raise ValueError(f"{version} is already deployed")
    _write_pointer(version, sha, prev.get("version"), by, root)
    log_event("rollback", None, root, frm=prev.get("version"), to=version, sha=sha, reason=reason, by=by,
              relayed_by=relayed_by, quote=quote)
