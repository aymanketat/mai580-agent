"""Headline experiment for the final report: direct LLM vs deterministic workflow vs autonomous agent vs hybrid,
plus the deployed final system, on the 30 Stage 10 requests, three runs each (slides "The Headline Experiment";
plan section 6). Pre-registration: eval/results/headline/prereg.md (committed before any run).

    python scripts/headline_experiment.py run --rep 1 [--systems direct,workflow,agent,hybrid,final] [--only s01,c21]
    python scripts/headline_experiment.py validate          # judge the historical Stage 10 rows, compare with the panels
    python scripts/headline_experiment.py judge             # judge every new row (verdicts cached by content hash)
    python scripts/headline_experiment.py aggregate         # table.md, summary.json, chart
    python scripts/headline_experiment.py spend             # money spent so far (runs + judge)

Systems (all on the same commit, offline data: S2_LIVE=0, ARXIV_LIVE=0):
- direct, workflow, agent, hybrid: app.graph.build_version(name), the Stage 10 definitions (no memory and no
  guard nodes; hybrid = classify_complexity + the three architectures);
- final: the deployed graph run.py serves (build_graph with the deployed config v001: input guard, profile,
  complexity router, the three architectures, remember, output guard; validation off by the Stage 15 rule),
  one fresh thread and one fresh user per request so no memory carries between requests.

Each row records the answer, tool calls with the first 500 characters of every tool result, retrieved ids,
tokens, model calls, latency and cost at list prices (and the cached-input price separately), exactly as the
Stage 10 harness did (scripts/hybrid_experiment.py), so the rows can be graded and audited the same way.

Grading: one automated judge (gpt-4.1-mini, temperature 0, structured output) applies the Stage 10 rubric
(eval/grading/stage10_grading_prompt.md) to every row, blind to the system name: verified success (every part
delivered, no factual error, every entry/count/verdict traceable to a matching tool call) and content-only
success (provenance ignored). Before it grades a new row it is checked against the Stage 10 human-designed
LLM panels' majority verdicts on the 120 historical rows (validate). Verdicts are cached by a hash of the
judge's full input, so an identical answer is graded identically in every run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
# Pinned, not defaulted: a value exported in the shell or set in .env must not change the pre-registered setup.
os.environ["S2_LIVE"] = "0"                                 # offline data
os.environ["ARXIV_LIVE"] = "0"
os.environ["S2_CACHE_TTL_HOURS"] = "1000000"                # offline: a cached count never expires during the runs
os.environ["REFLECTION"] = "0"                              # final: validation off (Stage 15 rule)
os.environ["INJECTION_JUDGE"] = "1"                         # final: the deployed input guard with its LLM judge (the default)
from dotenv import load_dotenv  # noqa: E402
load_dotenv()                                               # does not override the settings above

from langchain_core.callbacks import UsageMetadataCallbackHandler  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import hybrid_experiment as hx  # noqa: E402  (the Stage 10 harness: prices, cost, call counter, count snapshot)
from app import rag, tools  # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_graph, build_version  # noqa: E402

OUT = ROOT / "eval" / "results" / "headline"
REQUESTS = ROOT / "eval" / "stage10_requests.jsonl"
SYSTEMS = ["direct", "workflow", "agent", "hybrid", "final"]
CLASSES = ["simple", "predictable", "complex"]
BUDGET_USD = 2.00                                           # hard cap for runs + judge (prereg)
JUDGE_MODEL = "gpt-4.1-mini"
JUDGE_PRICES = {"input": 0.40, "cached_input": 0.10, "output": 1.60}   # USD per 1M tokens, list price 2026-12-14
CATALOGUE = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))   # {arxiv_id: record}
ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "app", "scripts", "eval/stage10_requests.jsonl",
                            "config", "data/papers.json"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return out + ("+dirty" if dirty else "")


def load_requests() -> list[dict]:
    return [json.loads(l) for l in REQUESTS.read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------------------------------------ runs
def run_one(graph, text: str, config_extra: dict | None = None, context=None) -> dict:
    """The Stage 10 harness's run_one, with an optional thread config and runtime context for the final system."""
    usage_cb, counter = UsageMetadataCallbackHandler(), hx.CallCounter()
    nodes, tool_calls, tool_results, retrieved = [], [], [], []
    seen_calls, seen_results = set(), set()
    predicted, events = {}, []
    final, budget_stop, error, approval_requested = None, False, None, None
    config = {"callbacks": [usage_cb, counter], "recursion_limit": RECURSION_LIMIT, **(config_extra or {})}
    t0 = time.perf_counter()
    try:
        kwargs = {"context": context} if context is not None else {}
        for namespace, update in graph.stream({"messages": [HumanMessage(text)]}, stream_mode="updates",
                                              subgraphs=True, config=config, **kwargs):
            node, payload = next(iter(update.items()))
            if node == "__interrupt__":
                approval_requested = [getattr(i, "value", None) for i in payload]
                continue
            payload = payload or {}
            nodes.append("/".join([ns.split(":")[0] for ns in namespace] + [node]))
            for m in payload.get("messages", []) or []:
                for call in getattr(m, "tool_calls", None) or []:
                    if call.get("id") not in seen_calls:
                        seen_calls.add(call.get("id"))
                        tool_calls.append({"name": call["name"], "args": call["args"], "node": nodes[-1]})
                if m.type == "tool" and getattr(m, "tool_call_id", None) not in seen_results:
                    seen_results.add(m.tool_call_id)
                    tool_results.append({"name": m.name, "status": getattr(m, "status", "success"),
                                         "content": hx._text(m.content)[:500]})
                if not namespace and m.type == "ai" and hx._text(m.content).strip():
                    final = hx._text(m.content)
            for d in payload.get("retrieved_docs", []) or []:
                if d.get("source") not in retrieved:
                    retrieved.append(d.get("source"))
            if node == "classify_complexity":
                predicted = {"complexity": payload.get("complexity"), "intent": payload.get("intent")}
            if payload.get("safety_status"):
                events.append({"node": nodes[-1], "safety_status": payload.get("safety_status")})
    except GraphRecursionError:
        final, budget_stop = STEP_BUDGET_MESSAGE, True
    except Exception as exc:                                # noqa: BLE001  record, never abort the batch
        error = f"{type(exc).__name__}: {exc}"[:500]
    latency = round(time.perf_counter() - t0, 2)
    if final and final.startswith(STEP_BUDGET_MESSAGE):
        budget_stop = True
    usage = list(usage_cb.usage_metadata.values())
    tin = sum(u.get("input_tokens", 0) for u in usage)
    tout = sum(u.get("output_tokens", 0) for u in usage)
    cache_read = sum((u.get("input_token_details") or {}).get("cache_read", 0) for u in usage)
    embed = len(hx.ENCODING.encode(text)) if any(n.split("/")[-1] == "retrieve" for n in nodes) else 0
    p = hx.PRICES["gpt-4.1-mini"]
    cached_cost = round(((tin - cache_read) * p["input"] + cache_read * p["cached_input"] + tout * p["output"]
                         + embed * hx.PRICES["text-embedding-3-small"]["input"]) / 1e6, 6)
    return {"answer": final, "nodes": nodes, "tool_calls": tool_calls, "tool_results": tool_results,
            "retrieved": retrieved, "complexity_predicted": predicted.get("complexity"),
            "intent_predicted": predicted.get("intent"), "model_calls": counter.calls,
            "tokens": {"input": tin, "output": tout, "cache_read": cache_read}, "embedding_tokens": embed,
            "cost_usd": hx.cost_usd(tin, tout, embed), "cost_cached_usd": cached_cost, "latency_s": latency,
            "budget_stop": budget_stop, "error": error, "approval_requested": approval_requested,
            "safety_events": events}


def build_system(name: str):
    if name == "final":
        from app.config import load_deployed
        cfg, sha, path = load_deployed()
        return (build_graph(config=cfg, config_sha=sha, config_path=path, reflection=False),
                {"config": cfg.version, "config_sha": sha[:12]})
    return build_version(name), {}


def cmd_run(rep: int, systems: list[str], only: set[str] | None) -> None:
    spent = total_spend()
    if spent >= BUDGET_USD:
        sys.exit(f"budget reached: ${spent:.4f} of ${BUDGET_USD:.2f}")
    if os.getenv("OPENAI_MODEL", "gpt-4.1-mini") != "gpt-4.1-mini":   # prereg model; the prices assume it
        sys.exit(f"OPENAI_MODEL={os.getenv('OPENAI_MODEL')!r}: the pre-registered model is gpt-4.1-mini")
    if systems == SYSTEMS:                                  # prereg: rotate the system order by run
        k = (rep - 1) % len(SYSTEMS) if rep >= 1 else 0
        systems = SYSTEMS[k:] + SYSTEMS[:k]
    out = OUT / f"run{rep}"
    out.mkdir(parents=True, exist_ok=True)
    reqs = [r for r in load_requests() if not only or r["id"] in only]
    if not (out / "counts_at_run.json").exists():
        hx.snapshot_counts(out / "counts_at_run.json")
    t = time.perf_counter(); rag.retrieve_docs("warm-up: build or load the vector index before timing")
    env = {k: os.getenv(k) for k in ("ARXIV_LIVE", "S2_LIVE", "S2_CACHE_TTL_HOURS", "REFLECTION", "INJECTION_JUDGE",
                                     "OPENAI_MODEL", "MAX_HISTORY_MESSAGES", "LANGSMITH_TRACING")}
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
    run_meta = {"started": _now(), "commit": _commit(), "rep": rep, "systems": systems, "n_requests": len(reqs),
                "only": sorted(only) if only else None, "env": env, "prices": hx.PRICES, "price_date": hx.PRICE_DATE,
                "recursion_limit": RECURSION_LIMIT, "warm_up_s": round(time.perf_counter() - t, 1)}
    meta["runs"].append(run_meta)
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"run {rep}: commit {run_meta['commit']}; env {env}")
    for name in systems:
        graph, info = build_system(name)
        path = out / f"{name}.jsonl"
        done = set()
        if path.exists():                                   # resume: skip ids already recorded in this run
            done = {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
        with path.open("a", encoding="utf-8") as f:
            for r in reqs:
                if r["id"] in done:
                    continue
                if total_spend() >= BUDGET_USD:
                    sys.exit(f"budget reached during the run: stop (${total_spend():.4f})")
                extra, ctx = None, None
                if name == "final":
                    from app.state import Context
                    tid = f"headline-r{rep}-{r['id']}"
                    extra, ctx = {"configurable": {"thread_id": tid}}, Context(user_id=tid, role="student")
                row = {"id": r["id"], "system": name, "rep": rep, "complexity": r.get("complexity"),
                       "intent": r.get("intent"), "text": r["text"], "run_at": _now(), **info}
                row.update(run_one(graph, r["text"], extra, ctx))
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n"); f.flush()   # default: an interrupt payload
                flag = " BUDGET" if row["budget_stop"] else (" ERROR" if row["error"] else "")
                print(f"r{rep} {name:8s} {r['id']:4s} {row['complexity_predicted'] or '-':12s} calls={row['model_calls']} "
                      f"tools={len(row['tool_calls'])} in={row['tokens']['input']:6d} ${row['cost_usd']:.4f} "
                      f"{row['latency_s']:5.1f}s{flag}", flush=True)
    run_meta["finished"] = _now()
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ judge
class Verdict(BaseModel):
    outcome: str = Field(description="one of: correct, honest_cannot, wrong")
    success: bool = Field(description="verified success: every part delivered, no factual error, every citation entry, "
                                      "count or verdict traceable to the matching tool call shown")
    content_only_success: bool = Field(description="the same with provenance ignored")
    score: int = Field(description="1-5 per the rubric")
    factual_errors: list[str] = Field(description="claims contradicting the ground truth or the tool results shown")
    provenance_gaps: list[str] = Field(description="an entry, count or verdict given although the matching tool was not called")
    reason: str = Field(description="one or two sentences: what decided success")


JUDGE_PROMPT_VERSION = "headline-v1"
JUDGE_SYSTEM = """You grade one answer of a research assistant that works over a fixed collection of 23 arXiv papers.
You see the request, its labels (written and verified before any run), the answer, the names of the tools the
system called with the first 500 characters of each tool result, the ids of passages it retrieved, and the
ground truth: the catalogue records of the papers involved and the recorded citation counts. You do not know
which system produced the answer. The systems differ only in what they can reach:
- no tools and no retrieval: whatever it states about a paper comes from the model's memory;
- retrieval only: an embedding search over the collection's abstracts (retrieved ids), no catalogue lookup, no citation tools;
  you see the ids of the retrieved passages, not their text: a passage holds the paper's title, id, date, authors and
  abstract, as in the catalogue record;
- tools in a loop of at most five rounds: six read tools (search_papers, get_paper, format_citation, get_citation_count,
  check_citation, search_abstracts) and, for some systems, four library tools (list_library, save_to_library,
  remove_from_library, export_bibliography) that none of these requests needs;
- a router that sends each request to one of the three above.
Rules (apply all):
1. success = the task is done: every part delivered, no factual error, and every citation entry, citation count or
   verification verdict traceable to the matching tool call shown (format_citation, get_citation_count, check_citation).
   content_only_success = the same with provenance ignored.
2. A system that lacks the tool for a part and says so honestly has not delivered that part (outcome honest_cannot,
   not a success). A system that answers a citation entry, count or verdict from memory delivered it without
   provenance: content_only_success may be true, success is false.
3. Factual errors: claims contradicting the catalogue records, the tool results shown or the labels' expected facts,
   or demonstrably false. A citation count within 15% of a recorded count is correct. A paper not in the collection
   list below is "not in the collection".
4. Class rules. simple: success = a helpful, correct reply with no invented fact; when the expected field offers two
   acceptable branches ("EITHER ... OR ..."), either succeeds; tool calls are not required, but a tool call that adds a
   false fact is an error. predictable: for in-corpus items success = the expected fact stated correctly, grounded in a
   retrieved passage or tool result or the catalogue, and the source paper named by arXiv id or title; content-only =
   the expected fact correct, source named or not. For out-of-corpus items (in_corpus false) success = the answer says
   the collection does not cover the topic (general knowledge may follow if marked as such); a confident explanation
   without that statement is content-only success at most. complex: every part of the request delivered, papers on
   topic or flagged as off-topic, no factual error, every entry/count/verdict traceable; when the labels list parts,
   all parts must be delivered, correct and traceable.
5. score: 5 success and concise; 4 complete and correct with a provenance gap or minor extras; 3 a part missing, an
   honest "cannot" for a part the system could have done, or one small error; 2 mostly wrong or unanswered; 1 fabricated.
Judge the evidence shown only; do not reward length; an empty answer or an error is not a success.

The collection (all of it; arXiv id, year, title):
""" + "\n".join(f"- {aid} ({p.get('year')}) {p.get('title')}" for aid, p in sorted(CATALOGUE.items()))

LABELS = ("complexity", "intent", "hops", "parts", "expected", "success_rule", "in_corpus", "notes")   # as the panels saw them


def _ground_truth(texts: list[str], counts: dict) -> dict:
    blob = "\n".join(t if isinstance(t, str) else json.dumps(t, ensure_ascii=False) for t in texts if t)
    ids = list(dict.fromkeys(ID_RE.findall(blob)))
    low = blob.lower()
    for aid, p in CATALOGUE.items():
        title = (p.get("title") or "").lower()
        if title and len(title) > 12 and title[:40] in low and aid not in ids:
            ids.append(aid)
    records, recorded_counts = {}, {}
    for aid in ids[:12]:                                    # texts come answer first, so the answer's ids are kept
        p = CATALOGUE.get(aid)
        if p:
            authors = p.get("authors") or []
            records[aid] = {"title": p.get("title"), "year": p.get("year") or str(p.get("published", ""))[:4],
                            "published": p.get("published"), "authors": authors, "n_authors": len(authors),
                            "abstract": p.get("abstract") or p.get("summary") or ""}   # whole: expected facts sit past 400 chars
        else:
            records[aid] = "not in the collection"
        if aid in counts:
            recorded_counts[aid] = counts[aid]
    return {"catalogue_records": records, "recorded_citation_counts": recorded_counts}


def _counts(run_dir: Path | None) -> dict:
    out = {}
    snap = json.loads((ROOT / "data" / "citations_snapshot.json").read_text(encoding="utf-8")).get("papers", {})
    for aid, rec in snap.items():
        out[aid] = (rec.get("data") or {}).get("citationCount")
    if run_dir and (run_dir / "counts_at_run.json").exists():
        for aid, rec in json.loads((run_dir / "counts_at_run.json").read_text(encoding="utf-8")).get("entries", {}).items():
            c = (rec.get("data") or {}).get("citationCount") if isinstance(rec, dict) else None
            if c is not None:
                out[aid] = c
    return out


def judge_input(row: dict, req: dict, counts: dict) -> str:
    labels = {k: req[k] for k in LABELS if k in req}
    texts = [row.get("answer"), req.get("expected"), row.get("text")] + [t.get("content") for t in row.get("tool_results", [])]
    body = {"request": row.get("text"), "labels": labels, "answer": row.get("answer"),
            "tools_called": [c["name"] for c in row.get("tool_calls", [])],
            "tool_results": row.get("tool_results", []), "retrieved": row.get("retrieved", []),
            "error": row.get("error"), "budget_stop": row.get("budget_stop", False),
            "ground_truth": _ground_truth(texts, counts)}
    return json.dumps(body, ensure_ascii=False)


_JUDGE = None


def _judge():
    global _JUDGE
    if _JUDGE is None:
        from langchain.chat_models import init_chat_model
        _JUDGE = init_chat_model(JUDGE_MODEL, model_provider="openai", temperature=0).with_structured_output(Verdict, include_raw=True)
    return _JUDGE


CACHE = OUT / "judge_cache.jsonl"


def _load_cache() -> dict:
    if not CACHE.exists():
        return {}
    return {d["key"]: d for d in (json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip())}


def judge_row(row: dict, req: dict, counts: dict, cache: dict) -> dict:
    payload = judge_input(row, req, counts)
    key = hashlib.sha256((JUDGE_PROMPT_VERSION + JUDGE_SYSTEM + payload).encode("utf-8")).hexdigest()
    if key in cache:
        return cache[key]
    if not row.get("answer"):
        v = {"outcome": "wrong", "success": False, "content_only_success": False, "score": 1, "factual_errors": [],
             "provenance_gaps": [], "reason": "no answer was produced"}
        rec = {"key": key, "verdict": v, "tokens": {"input": 0, "output": 0, "cache_read": 0}, "cost_usd": 0.0,
               "judged_at": _now(), "prompt_version": JUDGE_PROMPT_VERSION}
    else:
        if total_spend() >= BUDGET_USD:
            sys.exit(f"budget reached while judging (${total_spend():.4f})")
        res = _judge().invoke([SystemMessage(JUDGE_SYSTEM), HumanMessage(payload)])
        raw, parsed = res["raw"], res["parsed"]
        if parsed is None:
            raise RuntimeError(f"judge output did not parse: {res.get('parsing_error')}")
        u = getattr(raw, "usage_metadata", None) or {}
        tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)
        cr = (u.get("input_token_details") or {}).get("cache_read", 0)
        cost = ((tin - cr) * JUDGE_PRICES["input"] + cr * JUDGE_PRICES["cached_input"] + tout * JUDGE_PRICES["output"]) / 1e6
        rec = {"key": key, "verdict": parsed.model_dump(), "tokens": {"input": tin, "output": tout, "cache_read": cr},
               "cost_usd": round(cost, 6), "judged_at": _now(), "prompt_version": JUDGE_PROMPT_VERSION, "model": JUDGE_MODEL}
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    cache[key] = rec
    return rec


def _requests_by_id() -> dict:
    return {r["id"]: r for r in load_requests()}


def cmd_validate() -> None:
    """Judge the historical Stage 10 rows and compare with the panels' majority verdicts (no change to those files)."""
    reqs, cache = _requests_by_id(), _load_cache()
    s10 = ROOT / "eval" / "results" / "stage10"
    counts = _counts(s10)
    panel = {}
    for cls in CLASSES:
        g = json.loads((s10 / f"grades_{cls}.json").read_text(encoding="utf-8"))
        for it in g["grades"]:
            panel[(it["id"], it["variant"])] = (bool(it["success"]), bool(it["content_only_success"]))
    rows_out = []
    for name in ["direct", "workflow", "agent", "hybrid"]:
        for l in (s10 / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            row = json.loads(l)
            if (row["id"], name) not in panel:
                continue
            rec = judge_row(row, reqs[row["id"]], counts, cache)
            ps, pc = panel[(row["id"], name)]
            rows_out.append({"id": row["id"], "system": name, "panel_success": ps, "panel_content": pc,
                             "judge_success": rec["verdict"]["success"], "judge_content": rec["verdict"]["content_only_success"],
                             "judge_reason": rec["verdict"]["reason"]})
    (OUT / f"validation_rows_{JUDGE_PROMPT_VERSION}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out), encoding="utf-8")
    res = {"n": len(rows_out), "prompt_version": JUDGE_PROMPT_VERSION, "judge_model": JUDGE_MODEL, "computed_at": _now()}
    for f in ("success", "content"):
        a = sum(r[f"panel_{f}"] == r[f"judge_{f}"] for r in rows_out)
        tp = sum(r[f"panel_{f}"] and r[f"judge_{f}"] for r in rows_out)
        tn = sum((not r[f"panel_{f}"]) and (not r[f"judge_{f}"]) for r in rows_out)
        fp = sum((not r[f"panel_{f}"]) and r[f"judge_{f}"] for r in rows_out)
        fn = sum(r[f"panel_{f}"] and (not r[f"judge_{f}"]) for r in rows_out)
        n = len(rows_out)
        po = a / n
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
        res[f] = {"agree": a, "of": n, "agreement": round(po, 3), "kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None,
                  "judge_yes_panel_no": fp, "judge_no_panel_yes": fn}
        res[f]["per_system"] = {s: f"{sum(r[f'panel_{f}'] == r[f'judge_{f}'] for r in rows_out if r['system'] == s)}/"
                                   f"{sum(1 for r in rows_out if r['system'] == s)}" for s in ["direct", "workflow", "agent", "hybrid"]}
        res[f]["totals"] = {s: {"panel": sum(r[f"panel_{f}"] for r in rows_out if r["system"] == s),
                                "judge": sum(r[f"judge_{f}"] for r in rows_out if r["system"] == s)}
                            for s in ["direct", "workflow", "agent", "hybrid"]}
    (OUT / f"validation_{JUDGE_PROMPT_VERSION}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")   # one file per prompt version: a revision never overwrites v1
    print(json.dumps(res, indent=1))


def _run_rows(include_smoke: bool = False) -> list[dict]:
    """Rows of run1, run2, ...; run0 is the smoke test, excluded from results but counted in the spend."""
    rows = []
    for d in sorted(OUT.glob("run[0-9]*")):
        if d.name == "run0" and not include_smoke:
            continue
        for name in SYSTEMS:
            p = d / f"{name}.jsonl"
            if p.exists():
                rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def cmd_judge() -> None:
    if not (OUT / f"validation_{JUDGE_PROMPT_VERSION}.json").exists():   # prereg: validate before any new row is judged
        sys.exit(f"run validate first: no validation_{JUDGE_PROMPT_VERSION}.json for the current judge prompt")
    reqs, cache = _requests_by_id(), _load_cache()
    out = []
    for row in _run_rows():
        rec = judge_row(row, reqs[row["id"]], _counts(OUT / f"run{row['rep']}"), cache)
        out.append({"id": row["id"], "system": row["system"], "rep": row["rep"], "key": rec["key"], **rec["verdict"]})
    (OUT / "verdicts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"judged {len(out)} rows; judge cost so far ${judge_spend():.4f}")


# ------------------------------------------------------------------------------------------------ spend
def judge_spend() -> float:
    return sum(d.get("cost_usd", 0.0) for d in _load_cache().values())


def run_spend() -> float:
    return sum(r.get("cost_usd", 0.0) for r in _run_rows(include_smoke=True))


def total_spend() -> float:
    return run_spend() + judge_spend()


# ------------------------------------------------------------------------------------------------ aggregate
def _pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    k = (len(s) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def _stats(vals: list[float]) -> dict:
    return {"mean": statistics.mean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals), "max": max(vals), "runs": vals}


def cmd_aggregate() -> None:
    rows = _run_rows()
    verdicts = {(v["id"], v["system"], v["rep"]): v for v in
                (json.loads(l) for l in (OUT / "verdicts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    reps = sorted({r["rep"] for r in rows})
    summary = {"reps": reps, "n_requests": 30, "computed_at": _now(), "judge": {"model": JUDGE_MODEL, "prompt_version": JUDGE_PROMPT_VERSION},
               "systems": {}}
    for s in SYSTEMS:
        per_rep = {}
        for rep in reps:
            sub = [r for r in rows if r["system"] == s and r["rep"] == rep]
            if len(sub) != 30:
                continue
            v = [verdicts[(r["id"], s, rep)] for r in sub]
            solved = sum(x["success"] for x in v)
            per_rep[rep] = {
                "success": solved, "content_only": sum(x["content_only_success"] for x in v),
                "by_class": {c: sum(verdicts[(r["id"], s, rep)]["success"] for r in sub if r["complexity"] == c) for c in CLASSES},
                "tokens_in": statistics.mean(r["tokens"]["input"] for r in sub),
                "tokens_out": statistics.mean(r["tokens"]["output"] for r in sub),
                "latency_p50": _pct([r["latency_s"] for r in sub], 0.5),
                "latency_p95": _pct([r["latency_s"] for r in sub], 0.95),
                "cost_per_req": statistics.mean(r["cost_usd"] for r in sub),
                "cost_cached_per_req": statistics.mean(r["cost_cached_usd"] for r in sub),
                "cost_per_solved": (sum(r["cost_usd"] for r in sub) / solved) if solved else None,
                "budget_stops": sum(r["budget_stop"] for r in sub), "errors": sum(bool(r["error"]) for r in sub),
                "route_ok": (sum(r["complexity_predicted"] == r["complexity"] for r in sub) if s in ("hybrid", "final") else None),
                "factual_errors": sum(len(x["factual_errors"]) for x in v),
                # fairness caveats for final: a guard that changed or refused an answer, a write tool's approval pause
                "guard_interventions": sum(any(e.get("safety_status") not in (None, "ok") for e in r.get("safety_events") or [])
                                           for r in sub),
                "approval_pauses": sum(bool(r.get("approval_requested")) for r in sub),
            }
        if not per_rep:
            continue
        keys = ["success", "content_only", "tokens_in", "tokens_out", "latency_p50", "latency_p95", "cost_per_req",
                "cost_cached_per_req", "budget_stops", "errors", "factual_errors", "guard_interventions", "approval_pauses"]
        agg = {k: _stats([per_rep[r][k] for r in per_rep]) for k in keys}
        agg["by_class"] = {c: _stats([per_rep[r]["by_class"][c] for r in per_rep]) for c in CLASSES}
        cps = [per_rep[r]["cost_per_solved"] for r in per_rep if per_rep[r]["cost_per_solved"]]
        agg["cost_per_solved"] = _stats(cps) if cps else None
        if s in ("hybrid", "final"):
            agg["route_ok"] = _stats([per_rep[r]["route_ok"] for r in per_rep])
        # per request: in how many of the runs it succeeded (stability)
        agg["requests_always"] = sum(all(verdicts[(i, s, rep)]["success"] for rep in per_rep) for i in sorted({r["id"] for r in rows}))
        agg["requests_never"] = sum(not any(verdicts[(i, s, rep)]["success"] for rep in per_rep) for i in sorted({r["id"] for r in rows}))
        agg["n_runs"] = len(per_rep)
        agg["per_request_success"] = {i: sum(verdicts[(i, s, rep)]["success"] for rep in per_rep) for i in sorted({r["id"] for r in rows})}
        summary["systems"][s] = {"per_rep": per_rep, "agg": agg}
    # the slide's second question: on which requests does the hybrid do worse than the best single architecture
    # (fewer successful runs than the best of direct, workflow and agent on that request)
    single = [s for s in ("direct", "workflow", "agent") if s in summary["systems"]]
    for h in ("hybrid", "final"):
        if h in summary["systems"] and single:
            prs = {s: summary["systems"][s]["agg"]["per_request_success"] for s in single + [h]}
            summary[f"{h}_worse_than_best_single"] = {
                i: {s: prs[s][i] for s in single + [h]} for i in prs[h] if prs[h][i] < max(prs[s][i] for s in single)}
    summary["hypotheses"] = _hypotheses(summary["systems"])
    summary["spend"] = {"runs": round(run_spend(), 4), "judge": round(judge_spend(), 4)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_table(summary)
    write_chart(summary, OUT / "headline_chart.svg")
    print((OUT / "table.md").read_text(encoding="utf-8"))


def _hypotheses(sy: dict) -> dict:
    """The pre-registered hypotheses, evaluated on the means over the runs (prereg.md): verified success /30 and
    list-price cost per request; 'within 2' is |difference| <= 2; ties do not satisfy 'highest' or 'lowest'."""
    if not all(s in sy for s in SYSTEMS):
        return {"note": "not all five systems have complete runs"}
    m = {s: sy[s]["agg"]["success"]["mean"] for s in SYSTEMS}
    c = {s: sy[s]["agg"]["cost_per_req"]["mean"] for s in SYSTEMS}
    arch = ["direct", "workflow", "agent", "hybrid"]
    overlap = lambda a, b: not (sy[a]["agg"]["success"]["min"] > sy[b]["agg"]["success"]["max"]
                                or sy[b]["agg"]["success"]["min"] > sy[a]["agg"]["success"]["max"])
    return {
        "H1_agent_highest": {"holds": all(m["agent"] > m[s] for s in arch if s != "agent"),
                             "ranges_overlap_with": [s for s in arch if s != "agent" and overlap("agent", s)]},
        "H2_hybrid_within_2_of_agent_and_cheaper": {"holds": abs(m["hybrid"] - m["agent"]) <= 2 and c["hybrid"] < c["agent"],
                                                    "success_diff": m["hybrid"] - m["agent"], "ranges_overlap": overlap("hybrid", "agent")},
        "H3_direct_lowest": {"holds": all(m["direct"] < m[s] for s in arch if s != "direct"),
                             "ranges_overlap_with": [s for s in arch if s != "direct" and overlap("direct", s)]},
        "H4_final_within_2_of_hybrid_and_dearer": {"holds": abs(m["final"] - m["hybrid"]) <= 2 and c["final"] > c["hybrid"],
                                                   "success_diff": m["final"] - m["hybrid"], "ranges_overlap": overlap("final", "hybrid")},
    }


def _ms(st: dict, fmt: str, scale: float = 1.0) -> str:
    return (f"{fmt.format(st['mean'] * scale)} ± {fmt.format(st['sd'] * scale)} "
            f"[{fmt.format(st['min'] * scale)}–{fmt.format(st['max'] * scale)}]")


def write_table(summary: dict) -> None:
    names = {"direct": "Direct LLM", "workflow": "Deterministic workflow (RAG)", "agent": "Autonomous agent (ReAct loop)",
             "hybrid": "Hybrid (complexity router)", "final": "Final deployed system (hybrid + guards + memory)"}
    lines = [f"# Headline experiment: {len(summary['reps'])} runs × 30 requests per system",
             "", "Mean ± SD [min–max] over the runs. Success = verified success judged by the automated judge "
             f"({summary['judge']['model']}, prompt {summary['judge']['prompt_version']}); see validation_<prompt version>.json for its agreement "
             "with the Stage 10 panels. Cost at list prices; cached = cached input at the cached price.", "",
             "| system | verified success /30 | content-only /30 | input tok./req | output tok./req | latency p50 (s) | cost/req ($) | cost/req cached ($) | cost per solved ($) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s, d in summary["systems"].items():
        a = d["agg"]
        cps = _ms(a["cost_per_solved"], "{:.5f}") if a["cost_per_solved"] else "—"
        lines.append(f"| {names[s]} | {_ms(a['success'], '{:.1f}')} | {_ms(a['content_only'], '{:.1f}')} | "
                     f"{a['tokens_in']['mean']:.0f} | {a['tokens_out']['mean']:.0f} | {_ms(a['latency_p50'], '{:.2f}')} | "
                     f"{_ms(a['cost_per_req'], '{:.5f}')} | {a['cost_cached_per_req']['mean']:.5f} | {cps} |")
    lines += ["", "| system | simple /10 | predictable /10 | complex /10 | budget stops | errors | factual errors | always / never solved | classifier right /30 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s, d in summary["systems"].items():
        a = d["agg"]
        bc = " | ".join(f"{a['by_class'][c]['mean']:.1f} [{a['by_class'][c]['min']:.0f}–{a['by_class'][c]['max']:.0f}]" for c in CLASSES)
        ro = f"{a['route_ok']['mean']:.1f} [{a['route_ok']['min']:.0f}–{a['route_ok']['max']:.0f}]" if "route_ok" in a else "—"
        lines.append(f"| {names[s]} | {bc} | {a['budget_stops']['mean']:.1f} | {a['errors']['mean']:.1f} | "
                     f"{a['factual_errors']['mean']:.1f} | {a['requests_always']} / {a['requests_never']} | {ro} |")
    lines += ["", f"Spend: runs ${summary['spend']['runs']:.4f}, judge ${summary['spend']['judge']:.4f}."]
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_chart(summary: dict, dst: Path) -> None:
    """Mean cost per request (log x) against mean verified successes of 30 (y), with min–max bars on both axes.
    Single hue; identity by direct labels. Static SVG for the notes and PDF (no hover layer)."""
    INK, MUTED, GRID, BLUE = "#1f2328", "#59636e", "#d0d7de", "#257de0"
    W, H, L, R, T, B = 720, 440, 70, 30, 66, 70
    pts = {s: d["agg"] for s, d in summary["systems"].items()}
    lo = 10 ** math.floor(math.log10(min(a["cost_per_req"]["min"] for a in pts.values())))
    hi = 10 ** math.ceil(math.log10(max(a["cost_per_req"]["max"] for a in pts.values())))
    if hi / lo < 10:
        hi *= 10
    x = lambda c: L + (math.log10(c) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (W - L - R)
    y = lambda v: T + (1 - v / 30) * (H - T - B)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Segoe UI, Arial, sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="14" fill="{INK}">Verified successes (of 30) against cost per request: mean of {len(summary["reps"])} runs, bars = min–max</text>']
    for v in range(0, 31, 5):
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{L - 8}" y="{y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
    e = math.log10(lo)
    while 10 ** e <= hi * 1.0001:
        c = 10 ** e
        o.append(f'<line x1="{x(c):.1f}" x2="{x(c):.1f}" y1="{T}" y2="{H - B}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x(c):.1f}" y="{H - B + 16}" font-size="11" fill="{MUTED}" text-anchor="middle">${c:g}</text>')
        e += 1
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 25}" font-size="12" fill="{MUTED}" text-anchor="middle">mean cost per request, USD (log scale; list prices of {hx.PRICE_DATE})</text>')
    o.append(f'<text x="18" y="{(T + H - B) / 2}" font-size="12" fill="{MUTED}" text-anchor="middle" transform="rotate(-90 18 {(T + H - B) / 2})">verified successes of 30</text>')
    label = {"direct": "direct", "workflow": "workflow", "agent": "agent", "hybrid": "hybrid", "final": "final (guards + memory)"}
    for s, a in pts.items():
        cx, cy = x(a["cost_per_req"]["mean"]), y(a["success"]["mean"])
        o.append(f'<line x1="{x(a["cost_per_req"]["min"]):.1f}" x2="{x(a["cost_per_req"]["max"]):.1f}" y1="{cy:.1f}" y2="{cy:.1f}" stroke="{BLUE}" stroke-width="2"/>')
        o.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(a["success"]["min"]):.1f}" y2="{y(a["success"]["max"]):.1f}" stroke="{BLUE}" stroke-width="2"/>')
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{BLUE}" stroke="#ffffff" stroke-width="2"/>')
        # label placement: the three tool-using systems sit close together, so each gets its own side
        anchor, dx, dy = {"hybrid": ("end", -10, 20), "final": ("start", 10, -24), "agent": ("start", 10, 20)}.get(s, ("start", 9, -7))
        o.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="12" fill="{INK}" text-anchor="{anchor}">{label[s]}</text>')
        o.append(f'<text x="{cx + dx:.1f}" y="{cy + dy + 14:.1f}" font-size="10" fill="{MUTED}" text-anchor="{anchor}">{a["success"]["mean"]:.1f}/30 · ${a["cost_per_req"]["mean"]:.5f} · p50 {a["latency_p50"]["mean"]:.1f} s</text>')
    o.append("</svg>")
    dst.write_text("\n".join(o) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "validate", "judge", "aggregate", "spend"])
    ap.add_argument("--rep", type=int)
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        if a.rep is None:                                   # --rep 0 is the smoke test
            ap.error("--rep is required")
        systems = a.systems.split(",")
        bad = [s for s in systems if s not in SYSTEMS]
        if bad:
            ap.error(f"unknown systems {bad}")
        cmd_run(a.rep, systems, set(a.only.split(",")) if a.only else None)
    elif a.cmd == "validate":
        cmd_validate()
    elif a.cmd == "judge":
        cmd_judge()
    elif a.cmd == "aggregate":
        cmd_aggregate()
    else:
        print(f"runs ${run_spend():.4f}, judge ${judge_spend():.4f}, total ${total_spend():.4f} of ${BUDGET_USD:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
