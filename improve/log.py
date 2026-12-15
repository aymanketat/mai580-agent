"""Stage 16: the improvement log (improve/log.jsonl), the only record of proposals, scores and decisions.

Every line is appended, never rewritten, and carries the sha256 of the line before it (prev_sha), so an edited or
removed line breaks the chain (verify_chain). One cycle ends with exactly one terminal event: proposal_invalid,
gate_rejected, inconclusive, rejected or deployed.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = ("proposal_invalid", "gate_rejected", "inconclusive", "rejected", "deployed")


def log_path(root: Path = ROOT) -> Path:
    return Path(root) / "improve" / "log.jsonl"


def _lines(root: Path = ROOT) -> list[str]:
    p = log_path(root)
    return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def log_event(event: str, cycle: int | None = None, root: Path = ROOT, **fields) -> dict:
    lines = _lines(root)
    prev = hashlib.sha256(lines[-1].encode("utf-8")).hexdigest() if lines else "0" * 64
    rec = {"seq": len(lines) + 1, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cycle": cycle,
           "event": event, **fields, "prev_sha": prev}
    p = log_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def events(root: Path = ROOT) -> list[dict]:
    return [json.loads(l) for l in _lines(root)]


def verify_chain(root: Path = ROOT) -> bool:
    lines = _lines(root)
    prev = "0" * 64
    for i, line in enumerate(lines, 1):
        rec = json.loads(line)
        if rec.get("prev_sha") != prev or rec.get("seq") != i:
            return False
        prev = hashlib.sha256(line.encode("utf-8")).hexdigest()
    return True


def spent(root: Path = ROOT) -> float:
    """USD the loop has spent so far: every logged 'cost' field."""
    return round(sum(float(e.get("cost") or 0) for e in events(root)), 4)


def terminal_events(cycle: int, root: Path = ROOT) -> list[str]:
    return [e["event"] for e in events(root) if e.get("cycle") == cycle and e["event"] in TERMINAL]
