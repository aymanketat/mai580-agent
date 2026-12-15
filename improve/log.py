"""Stage 16: the improvement log (improve/log.jsonl), the only record of proposals, scores and decisions.

Every line is appended, never rewritten, and carries the sha256 of the line before it (prev_sha). improve/log.head
holds the sha256 and the number of the last line, so an edited, removed or truncated line, including the last one,
breaks verify_chain (unless both files are rewritten together: this is tamper evidence for a local, single-user
project, not a security boundary). Lines are written with ensure_ascii, so no text in a record can split a line.
One cycle ends with exactly one terminal event: proposal_invalid, gate_rejected, inconclusive, rejected or deployed.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = ("proposal_invalid", "gate_rejected", "inconclusive", "rejected", "deployed")


def log_path(root: Path = ROOT) -> Path:
    return Path(root) / "improve" / "log.jsonl"


def head_path(root: Path = ROOT) -> Path:
    return Path(root) / "improve" / "log.head"


def _lines(root: Path = ROOT) -> list[str]:
    p = log_path(root)
    if not p.exists():
        return []
    return [l.rstrip("\r") for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]


def _sha(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def log_event(event: str, cycle: int | None = None, root: Path = ROOT, **fields) -> dict:
    lines = _lines(root)
    prev = _sha(lines[-1]) if lines else "0" * 64
    rec = {"seq": len(lines) + 1, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cycle": cycle,
           "event": event, **fields, "prev_sha": prev}
    line = json.dumps(rec, ensure_ascii=True)
    p = log_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")
    tmp = head_path(root).with_suffix(".tmp")
    tmp.write_text(json.dumps({"seq": rec["seq"], "sha256": _sha(line)}) + "\n", encoding="utf-8")
    os.replace(tmp, head_path(root))
    return rec


def events(root: Path = ROOT) -> list[dict]:
    return [json.loads(l) for l in _lines(root)]


def verify_chain(root: Path = ROOT) -> bool:
    lines = _lines(root)
    prev = "0" * 64
    for i, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            return False
        if rec.get("prev_sha") != prev or rec.get("seq") != i:
            return False
        prev = _sha(line)
    hp = head_path(root)
    if not lines:
        return not hp.exists()
    if not hp.exists():
        return False
    head = json.loads(hp.read_text(encoding="utf-8"))
    return head.get("seq") == len(lines) and head.get("sha256") == prev


def spent(root: Path = ROOT) -> float:
    """USD the loop has spent so far: every logged 'cost' field (baseline, proposer, each measurement with its judge
    allowance, and the logged estimate of any measurement that failed part-way)."""
    return round(sum(float(e.get("cost") or 0) for e in events(root)), 4)


def terminal_events(cycle: int, root: Path = ROOT) -> list[str]:
    return [e["event"] for e in events(root) if e.get("cycle") == cycle and e["event"] in TERMINAL]


def pending_cycles(root: Path = ROOT) -> list[int]:
    """Cycles that asked for a human decision and have no terminal event yet."""
    asked = {e["cycle"] for e in events(root) if e["event"] == "approval_requested"}
    done = {e["cycle"] for e in events(root) if e["event"] in TERMINAL}
    return sorted(asked - done)
