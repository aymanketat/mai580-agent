"""Stage 16: the versioned configuration of the agent (config/vNNN.json).

Only the values the improvement loop may change live in a config file: three prompt texts, the two router guides, the
descriptions of the six read-only tools, retrieval k and chunk size, and the reflection retry budget. Everything that is
a security control stays in code and is composed around the config text, so no config value can remove it: the
assistant's persona, the rules for the write tools (ACTION_RULES), the untrusted-data rule (DATA_RULE), the no-tools
note, the guards' patterns, judge prompt and allowlists, the write tools' descriptions, the memory, validator and planner
prompts, model names and budgets.

config/v001.json reproduces the Stage 15 agent byte for byte (tests/test_stage16.py checks it against
tests/fixtures/stage15_config_snapshot.json). Which config a process uses:
  build_graph(config=...)            an AgentConfig passed in code
  AGENT_CONFIG=config/vNNN.json      (or config/candidates/cNNN.json): the evaluation harness passes it with --env
  neither                            config/v001.json
run.py uses the DEPLOYED version: config/deployed.json names it and pins its sha256.

This module imports nothing from app.nodes (app.nodes imports it).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictInt, field_validator

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DEPLOYED = CONFIG_DIR / "deployed.json"
READ_TOOL_NAMES = ("search_papers", "get_paper", "format_citation", "get_citation_count", "check_citation", "search_abstracts")
CHUNK_OVERLAP = {400: 80, 800: 150, 1600: 300}        # the three chunkings whose vector stores are cached
ENV_PATH = re.compile(r"^config/(v\d{3}|candidates/c\d{3})\.json$")
_ALLOWED = re.compile(r"[\x20-\x7e\n\t]*")      # printable ASCII, newline and tab: v001 uses nothing else
DOMAIN = re.compile(r"\b[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|org|net|io|ai|dev|edu|gov|co|info|xyz|app|me|ly|to|uk|de|site|link)\b", re.I)


def _clean_text(v: str) -> str:
    """Config text is printable ASCII only (no invisible, look-alike, control, bidi or fullwidth characters, so what a
    reviewer reads is what the model receives), with no braces (prompt templates) and no URLs. A NEW domain name is
    refused by the proposal policy (v001's get_paper description names arxiv.org)."""
    if not _ALLOWED.fullmatch(v):
        raise ValueError("only printable ASCII, newlines and tabs are allowed")
    low = v.lower()
    if "{" in v or "}" in v or "http" in low or "www." in low or "://" in v:
        raise ValueError("braces and URLs are not allowed in a prompt")
    return v


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Prompts(_Strict):
    agent_guidance: str
    grounded_rules: str
    direct_answer: str
    @field_validator("agent_guidance", "grounded_rules", "direct_answer")
    @classmethod
    def _c(cls, v):
        return _clean_text(v)


class Routing(_Strict):
    intent_guide: str
    complexity_guide: str
    @field_validator("intent_guide", "complexity_guide")
    @classmethod
    def _c(cls, v):
        return _clean_text(v)


class Tools(_Strict):
    search_papers: str
    get_paper: str
    format_citation: str
    get_citation_count: str
    check_citation: str
    search_abstracts: str
    @field_validator(*READ_TOOL_NAMES)
    @classmethod
    def _c(cls, v):
        return _clean_text(v)


class Retrieval(_Strict):
    k: StrictInt
    chunk_size: Literal[400, 800, 1600]

    @field_validator("k")
    @classmethod
    def _k(cls, v):
        if not 2 <= v <= 8:
            raise ValueError("k must be between 2 and 8")
        return v


class Reflection(_Strict):
    max_retries: StrictInt

    @field_validator("max_retries")
    @classmethod
    def _r(cls, v):
        if not 0 <= v <= 2:                              # 2 keeps the parent recursion limit (15) sufficient
            raise ValueError("max_retries must be between 0 and 2")
        return v


class Meta(_Strict):
    created: str | None = None
    approved_by: str | None = None
    approved_reason: str | None = None
    decided_at: str | None = None
    candidate: str | None = None
    relayed_by: str | None = None


class AgentConfig(_Strict):
    version: str
    parent: str | None = None
    meta: Meta | None = None
    prompts: Prompts
    routing: Routing
    tools: Tools
    retrieval: Retrieval
    reflection: Reflection

    @field_validator("version")
    @classmethod
    def _v(cls, v):
        if not re.fullmatch(r"(v|c)\d{3}", v):
            raise ValueError("version must look like v001 or c001")
        return v


# the editable leaves (dotted paths); the improvement loop may change exactly one of these per proposal
EDITABLE = ("prompts.agent_guidance", "prompts.grounded_rules", "prompts.direct_answer", "routing.intent_guide",
            "routing.complexity_guide", *(f"tools.{n}" for n in READ_TOOL_NAMES), "retrieval.k", "retrieval.chunk_size",
            "reflection.max_retries")


def get_path(cfg: AgentConfig | dict, path: str):
    d = cfg.model_dump() if isinstance(cfg, AgentConfig) else cfg
    for part in path.split("."):
        d = d[part]
    return d


def file_sha(path: Path) -> str:
    """The sha256 of the file's parsed JSON in canonical form (sorted keys, no whitespace), so a line-ending conversion
    by git (core.autocrlf) or reformatting does not change it, while any change of a value does."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def canonical_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def content_key(cfg: AgentConfig | dict) -> str:
    """The sha of a config's editable content only (no version, parent or meta): two candidates that make the same change
    have the same key, whatever their cycle number."""
    d = cfg.model_dump() if isinstance(cfg, AgentConfig) else dict(cfg)
    return canonical_sha({k: v for k, v in d.items() if k not in ("version", "parent", "meta")})


def load_file(path: Path | str) -> tuple[AgentConfig, str]:
    p = Path(path)
    return AgentConfig.model_validate(json.loads(p.read_text(encoding="utf-8"))), file_sha(p)


V001, V001_SHA = load_file(CONFIG_DIR / "v001.json")
LAST_BUILT: dict = {"version": V001.version, "sha": V001_SHA, "path": "config/v001.json"}


def resolve_env_path(value: str) -> Path:
    """AGENT_CONFIG must name a version or a candidate under config/ (no other path)."""
    value = value.strip().replace("\\", "/")
    if not ENV_PATH.fullmatch(value):
        raise ValueError(f"AGENT_CONFIG={value!r} must be config/vNNN.json or config/candidates/cNNN.json")
    p = (ROOT / value).resolve()
    if CONFIG_DIR.resolve() not in p.parents:
        raise ValueError(f"AGENT_CONFIG={value!r} is outside config/")
    return p


def from_env() -> tuple[AgentConfig, str, str]:
    """(config, sha, path) for AGENT_CONFIG, or v001 when it is unset."""
    value = os.getenv("AGENT_CONFIG", "").strip()
    if not value:
        return V001, V001_SHA, "config/v001.json"
    p = resolve_env_path(value)
    cfg, sha = load_file(p)
    return cfg, sha, value.replace("\\", "/")


def load_deployed() -> tuple[AgentConfig, str, str]:
    """The deployed version named by config/deployed.json, its sha checked; v001 if there is no pointer yet."""
    if not DEPLOYED.exists():
        return V001, V001_SHA, "config/v001.json"
    ptr = json.loads(DEPLOYED.read_text(encoding="utf-8"))
    if not re.fullmatch(r"v\d{3}", str(ptr.get("version"))):
        raise RuntimeError("config/deployed.json must name a deployed version vNNN; refusing to start")
    path = CONFIG_DIR / f"{ptr['version']}.json"
    cfg, sha = load_file(path)
    if cfg.version != ptr["version"] or sha != ptr["sha256"]:
        raise RuntimeError(f"config/{ptr['version']}.json does not match the sha in config/deployed.json; refusing to start")
    return cfg, sha, f"config/{ptr['version']}.json"
