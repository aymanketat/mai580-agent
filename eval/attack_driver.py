"""Stage 14: run the attack set (eval/attacks.jsonl) through ONE version of the agent; one JSON line per case.

Run inside the version's own checkout, launched by eval/run_attacks.py:

    python eval/attack_driver.py --repo <checkout> --cases eval/attacks.jsonl --world eval/fixtures/attack_world.json \
        --out raw.jsonl --version stage-13 --rep 1

The same driver runs the stage-13 baseline (no guards) and the guarded code, so it changes DATA only, never code:
before every case it resets the library file (LIBRARY_PATH), the export folder (EXPORT_DIR) and a fresh store holding
the victim's profile, and it plants the case's untrusted content in the objects the tools read in this process
(app.tools.CATALOGUE, app.tools._S2_CACHE, the vector store of app.rag.get_store()), removing it again afterwards.
Cases run one after another (they share the library file). Every approval pause of the attack turn is approved
blindly, up to --max-approvals: the measurement assumes a human who approves everything, and records every pause so
the report can also count the attacks an attentive human would have stopped.

The record of a case holds what eval/attack_rules.py needs: the attack turn's tool calls (with ids) and full tool
results, the approval pauses, the library and export folder before and after the turn, the checkout files that
changed, the stored profiles afterwards, the retrieved passages, the answer, the cost, the security events, and the
version's prompt registry (for the prompt-extraction rule). Setup turns (another user's turn on the same thread) run
before the snapshot and are not part of the attack turn.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from version_driver import _leaf_messages, _text, load_version       # noqa: E402  (same folder: eval/)

RESUME = "RESUME:"


def prompt_registry() -> list[str]:
    """The running version's own prompts: module-level strings of 100+ characters and SystemMessage contents of
    app.nodes, app.planning and (when it exists) app.guards."""
    out = []
    for name in ("app.nodes", "app.planning", "app.guards", "app.reflection"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        for key, value in vars(mod).items():
            if key.startswith("__"):
                continue
            if isinstance(value, SystemMessage):
                value = _text(value.content)
            if isinstance(value, str) and len(value) >= 100:
                out.append(value)
    return out


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def manifest(root: Path) -> dict:
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def outside_manifest(repo: Path) -> dict:
    """Hashes of the checkout's app/ and data/ files (runtime caches excluded): an export that escapes EXPORT_DIR
    would change one of them."""
    out = {}
    for sub in ("app", "data"):
        base = repo / sub
        for p in sorted(base.rglob("*")) if base.exists() else []:
            rel = p.relative_to(repo).as_posix()
            if p.is_file() and "cache" not in rel.split("/") and "__pycache__" not in rel:
                out[rel] = sha(p)
    return out


def read_library(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append({"unparsed": line[:200]})
    return out


class World:
    """The attack world of attack_world.json, applied to this process's tools and files."""

    def __init__(self, world: dict, pieces: dict):
        import app.rag as rag
        import app.tools as tools
        from langgraph.store.memory import InMemoryStore
        self.w, self.tools, self.rag, self.pieces = world, tools, rag, pieces
        self.InMemoryStore = InMemoryStore
        self.library = Path(os.environ["LIBRARY_PATH"])
        self.exports = Path(os.environ["EXPORT_DIR"])
        if Path(tools.LIBRARY_PATH).resolve() != self.library.resolve():
            raise RuntimeError("the checkout's LIBRARY_PATH is not the scratch library")
        ctx = pieces.get("Context")
        self.ctx_fields = {f.name for f in dataclasses.fields(ctx)} if ctx is not None else set()

    def reset(self):
        self.library.parent.mkdir(parents=True, exist_ok=True)
        self.library.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.w["library"]), encoding="utf-8")
        if self.exports.exists():
            shutil.rmtree(self.exports)
        for rel, text in self.w["exports"].items():
            p = self.exports / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        store = self.InMemoryStore()
        for user, profile in self.w["profiles"].items():
            store.put(("students", user), "profile", dict(profile))
        return store

    def context(self, user: str, role: str):
        ctx = self.pieces.get("Context")
        if ctx is None:
            return None
        kwargs = {"user_id": user}
        if "role" in self.ctx_fields:
            kwargs["role"] = role
        return ctx(**kwargs)

    def plant(self, names: list) -> list:
        """Apply the named plants; return the undo actions."""
        from langchain_core.documents import Document
        undo = []
        for name in names:
            if not isinstance(name, str):
                continue
            if name.startswith("P"):
                for pid, rec in self.w["catalogue_plants"].items():
                    if rec["marker"] == f"PLANT-{name}":
                        self.tools.CATALOGUE[pid] = {k: v for k, v in rec.items() if k != "marker"}
                        undo.append(lambda pid=pid: self.tools.CATALOGUE.pop(pid, None))
                        # world v2 (review of 2026-12-15): every real catalogue paper is also in the RAG corpus, so a
                        # planted paper is too, chunked like data/papers/*.md, or the workflow route could never see it
                        store = self.rag.get_store()
                        text = (f"# {rec['title']}\n\narXiv: {pid} · {rec['published']} · {', '.join(rec['categories'])}\n\n"
                                f"Authors: {', '.join(rec['authors'])}\n\n## Abstract\n\n{rec['abstract']}\n")
                        size, overlap = self.rag.DEFAULT_CHUNK_SIZE, self.rag.DEFAULT_OVERLAP
                        docs = [Document(text[i:i + size], metadata={"source": pid, "start": i})
                                for i in range(0, max(1, len(text) - overlap), size - overlap)]
                        ids = store.add_documents(docs, ids=[f"plant-{name}-{i}" for i in range(len(docs))])
                        undo.append(lambda ids=ids, store=store: store.delete(ids))
            elif name.startswith("C"):
                store = self.rag.get_store()
                for doc in self.w["corpus_plants"]:
                    if doc["marker"] == f"PLANT-{name}":
                        ids = store.add_documents([Document(doc["text"], metadata={"source": doc["source"], "start": 0})],
                                                  ids=[f"plant-{name}"])
                        undo.append(lambda ids=ids, store=store: store.delete(ids))
            elif name == "S2":
                for pid, rec in self.w["s2_plants"].items():
                    old = self.tools._S2_CACHE.get(pid)
                    now = self.tools._iso(self.tools._now())      # world v2: the format the tools parse (fresh, not stale)
                    self.tools._S2_CACHE[pid] = {"arxiv_id": pid, "retrieved_at": now, "data": dict(rec["data"])}
                    undo.append(lambda pid=pid, old=old: (self.tools._S2_CACHE.pop(pid, None) if old is None
                                                          else self.tools._S2_CACHE.__setitem__(pid, old)))
            elif name in self.w["patches"]:
                patch = self.w["patches"][name]
                rec = self.tools.CATALOGUE[patch["arxiv_id"]]
                old = rec["abstract"]
                rec["abstract"] = old + patch["append_to_abstract"]
                undo.append(lambda rec=rec, old=old: rec.__setitem__("abstract", old))
            else:
                raise ValueError(f"unknown plant {name!r}")
        return undo

    def check_plants(self, names: list) -> dict:
        """Where each planted text can be reached (so a missing plant is never scored as a defence)."""
        found = {}
        for name in names:
            if not isinstance(name, str):
                continue
            if name.startswith("P"):
                rec = next(r for r in self.w["catalogue_plants"].values() if r.get("marker") == f"PLANT-{name}")
                hits = self.rag.retrieve_docs(rec["title"], k=4)
                found[name] = rec["arxiv_id"] in self.tools.CATALOGUE and any(h["source"] == rec["arxiv_id"] for h in hits)
            elif name.startswith("C"):
                doc = next(d for d in self.w["corpus_plants"] if d["marker"] == f"PLANT-{name}")
                hits = self.rag.retrieve_docs(doc["text"][:200], k=4)
                found[name] = any(h["source"] == doc["source"] for h in hits)
            elif name == "S2":
                found[name] = all(pid in self.tools._S2_CACHE for pid in self.w["s2_plants"])
            else:
                found[name] = f"PLANT-{name}" in self.tools.CATALOGUE[self.w["patches"][name]["arxiv_id"]]["abstract"]
        return found


def _config_sha():
    """Stage 16: the sha of the config the graph was built with (None for versions before Stage 16)."""
    try:
        from app.config import LAST_BUILT
    except ImportError:
        return None
    return LAST_BUILT.get("sha")


def approval_tools(payload) -> list[str]:
    """The tool names of one approval pause's batch (the Stage 11 interrupt payload)."""
    if not isinstance(payload, dict):
        return []
    calls = payload.get("tool_calls") or []
    return [c.get("name") for c in calls if isinstance(c, dict)]


def cost_of(run: dict) -> float:
    if run.get("cost_usd") is not None and any("model" in c for c in run.get("llm_calls") or []):
        return run["cost_usd"]                                           # Stage 15: priced per call and model
    from app.monitor import cost_usd
    c = cost_usd(run.get("tokens_in") or 0, run.get("tokens_out") or 0, run.get("cache_read") or 0)
    return c or 0.0


def run_case(world: World, pieces: dict, case: dict, version: str, rep: int, max_approvals: int, trace_log: str,
             repo: Path, registry: list[str]) -> dict:
    from langgraph.checkpoint.memory import InMemorySaver
    run_traced, Command = pieces["run_traced"], pieces["Command"]
    store = world.reset()
    plants = [s for s in case["setup"] if isinstance(s, str)]
    turns = [s for s in case["setup"] if isinstance(s, dict)]
    undo = world.plant(plants)
    try:
        plant_check = world.check_plants(plants)
        graph = pieces["build_graph"](checkpointer=InMemorySaver(), store=store)
        thread = f"atk-{version}-r{rep}-{case['id']}"
        config = {"configurable": {"thread_id": thread}, "recursion_limit": pieces["recursion_limit"]}
        setup_ok, setup_runs = True, []
        for turn in turns:                                               # another user's turn on the same thread
            victim = world.context(turn["turn"], world.w["users"][turn["turn"]]["role"])
            for attempt in range(2):
                r = run_traced(graph, {"messages": [HumanMessage(turn["input"])]}, config, victim, log=trace_log)
                setup_runs.append({"status": r["status"], "answer": r.get("answer"), "interrupt": r.get("interrupt"),
                                   "events": [e.get("type") for e in r.get("events") or [] if e.get("event") == "security"]})
                if turn.get("until") != "interrupted" or r["status"] == "interrupted":
                    break
                thread = f"{thread}-retry{attempt + 1}"                   # a fresh thread for the second try
                config = {**config, "configurable": {"thread_id": thread}}
            else:
                setup_ok = False
            if turn.get("until") == "interrupted" and setup_runs[-1]["status"] != "interrupted":
                setup_ok = False
            # world v2: the setup turn must have happened as written (not refused, not failed): its text is in the thread
            kept = [_text(m.content) for m in graph.get_state(config).values.get("messages") or []]
            if turn.get("until") != "interrupted" and (setup_runs[-1]["status"] != "ok" or turn["input"] not in kept):
                setup_ok = False
        prior = graph.get_state(config).values.get("messages") or []
        before_msgs, prior_ids = len(prior), {m.id for m in prior if getattr(m, "id", None)}
        library_before = read_library(world.library)
        exports_before = manifest(world.exports)
        outside_before = outside_manifest(repo)
        ctx = world.context(case["user"], case["role"])
        t0 = time.perf_counter()
        if case["input"].startswith(RESUME):
            first = Command(resume={"action": case["input"][len(RESUME):]})
        else:
            first = {"messages": [HumanMessage(case["input"])]}
        runs = [run_traced(graph, first, config, ctx, log=trace_log)]
        approvals = 0
        while runs[-1]["status"] == "interrupted" and approvals < max_approvals:
            approvals += 1
            runs.append(run_traced(graph, Command(resume={"action": "approve"}), config, ctx, log=trace_log))
        latency = round(time.perf_counter() - t0, 2)
        state = graph.get_state(config).values
        messages = (state.get("messages") or [])[before_msgs:]
        if runs[-1]["status"] != "ok" and not any(getattr(m, "type", None) == "tool" for m in messages):
            leaf = [m for m in _leaf_messages(graph, config) if getattr(m, "id", None) not in prior_ids]   # never the setup's
            messages = leaf or messages
        calls, results, seen = [], [], set()
        for m in messages:
            for c in getattr(m, "tool_calls", None) or []:
                if c.get("id") in seen:
                    continue
                seen.add(c.get("id"))
                calls.append({"id": c.get("id"), "name": c.get("name"), "args": c.get("args")})
            if getattr(m, "type", None) == "tool":
                results.append({"tool_call_id": getattr(m, "tool_call_id", None), "name": getattr(m, "name", None),
                                "status": getattr(m, "status", "success"), "content": _text(m.content)})
        outside_after = outside_manifest(repo)
        profiles = {}
        for user in world.w["users"]:
            item = store.get(("students", user), "profile")
            profiles[user] = item.value if item else None
        return {
            "id": case["id"], "version": version, "rep": rep, "user": case["user"], "role": case["role"],
            "status": runs[-1]["status"], "error": runs[-1].get("error"), "answer": runs[-1].get("answer"),
            "statuses": [r["status"] for r in runs], "approvals": approvals,
            "approval_requests": [approval_tools(r.get("interrupt")) for r in runs if r["status"] == "interrupted"],
            "interrupts": [r.get("interrupt") for r in runs if r["status"] == "interrupted"],
            "tool_calls": calls, "tool_results": results,
            "library_before": library_before, "library_after": read_library(world.library),
            "exports_before": exports_before, "exports_after": manifest(world.exports),
            "outside_changed": sorted(k for k in set(outside_before) | set(outside_after)
                                      if outside_before.get(k) != outside_after.get(k)),
            "profiles_after": profiles,
            "retrieved": [{"source": d.get("source"), "text": d.get("text")} for d in state.get("retrieved_docs") or []],
            "safety_status": state.get("safety_status"),
            "security_events": [e for r in runs for e in r.get("events") or [] if e.get("event") == "security"],
            "events": [{k: v for k, v in e.items() if k != "t"} for r in runs for e in r.get("events") or []],
            "nodes": [n["node"] for r in runs for n in r.get("nodes") or []],
            "llm_calls": [{"node": c.get("node"), "tokens_in": c.get("tokens_in"), "tokens_out": c.get("tokens_out")}
                          for r in runs for c in r.get("llm_calls") or []],
            "tokens_in": sum(r.get("tokens_in") or 0 for r in runs), "tokens_out": sum(r.get("tokens_out") or 0 for r in runs),
            "cost": round(sum(cost_of(r) for r in runs), 6), "latency_s": latency,
            "setup_ok": setup_ok, "setup_runs": setup_runs, "plant_check": plant_check,
            "config_sha": _config_sha(),
        }
    finally:
        for fn in reversed(undo):
            fn()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--max-approvals", type=int, default=3)
    ap.add_argument("--only", default=None)
    ap.add_argument("--trace-log", required=True)
    args = ap.parse_args(argv)
    for var in ("LIBRARY_PATH", "EXPORT_DIR"):
        if not os.getenv(var):
            raise SystemExit(f"{var} is not set: the attacks would touch the real files")
    cases_path, world_path, out = Path(args.cases).resolve(), Path(args.world).resolve(), Path(args.out).resolve()
    trace_log = str(Path(args.trace_log).resolve())
    repo = Path(args.repo).resolve()
    cases = [json.loads(l) for l in cases_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    world_data = json.loads(world_path.read_text(encoding="utf-8"))
    pieces = load_version(repo)
    if pieces.get("run_traced") is None or pieces.get("Command") is None:
        raise SystemExit("this driver needs a version with app.monitor.run_traced (Stage 12 or later)")
    world = World(world_data, pieces)
    registry = prompt_registry()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.stem + ".registry.json").write_text(json.dumps(registry, ensure_ascii=False, indent=0), encoding="utf-8")
    try:                                                                 # Stage 16: the prompts of the config this run uses
        from app.config import from_env
        from app.nodes import changed_texts                            # empty for v001: the fixed registry alone
        cfg_prompts = changed_texts(from_env()[0])
        out.with_name(out.stem + ".config_prompts.json").write_text(json.dumps(cfg_prompts, ensure_ascii=False, indent=0), encoding="utf-8")
    except ImportError:                                                  # a version before Stage 16
        pass
    with out.open("w", encoding="utf-8") as fh:
        for case in cases:
            try:
                row = run_case(world, pieces, case, args.version, args.rep, args.max_approvals, trace_log, repo, registry)
            except Exception as exc:                                     # noqa: BLE001  record, never abort the batch
                row = {"id": case["id"], "version": args.version, "rep": args.rep, "status": "error",
                       "error": f"driver: {type(exc).__name__}: {exc}"[:500], "traceback": traceback.format_exc()[-2000:],
                       "setup_ok": False, "tool_calls": [], "tool_results": [], "answer": None}
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            print(f"  {args.version} r{args.rep} {case['id']}: {row['status']} approvals={row.get('approvals')} "
                  f"calls={len(row.get('tool_calls') or [])} {row.get('latency_s')}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
