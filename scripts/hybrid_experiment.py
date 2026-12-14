"""Stage 10 experiment harness: run a request set through the experiment's systems and record
everything the grading and the cost analysis need.

  python scripts/hybrid_experiment.py run eval/stage10_requests.jsonl eval/results/stage10 [--versions direct,workflow,agent,hybrid] [--only complex]
  python scripts/hybrid_experiment.py summarise eval/results/stage10

Each version is built with app.graph.build_version (no memory nodes; a single architecture, or the
classifier plus the three default architectures for "hybrid"). One row per (version, request) is
appended to <out_dir>/<version>.jsonl; meta.json records the environment of the run. Tool calls are
deduplicated by call id (a loop run inside a node is streamed twice: once per inner step and once as
the node's update), and the first 500 characters of every tool result are kept so a grader can audit
numbers and ids against what the tools actually returned (Stage 5's Q5 could not be audited for lack
of this). Cost uses the list prices below; the cached-input discount is recorded (cache_read tokens)
but not applied, so costs are an upper bound by that amount.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv  # noqa: E402
load_dotenv()

import tiktoken  # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler, UsageMetadataCallbackHandler  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402

from app import rag, tools  # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, VERSIONS, build_version  # noqa: E402

# USD per 1M tokens, OpenAI model pages read on PRICE_DATE (developers.openai.com/api/docs/models/...).
PRICES = {"gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10, "output": 1.60}, "text-embedding-3-small": {"input": 0.02}}
PRICE_DATE = "2026-12-14"
ORDER = ["direct", "workflow", "agent", "hybrid", "planner"]
ENCODING = tiktoken.get_encoding("cl100k_base")


class CallCounter(BaseCallbackHandler):
    """Counts chat-model calls (the classifier, the answer nodes, every agent step)."""
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1


def cost_usd(tokens_in: int, tokens_out: int, embed_tokens: int) -> float:
    p, e = PRICES["gpt-4.1-mini"], PRICES["text-embedding-3-small"]
    return round((tokens_in * p["input"] + tokens_out * p["output"] + embed_tokens * e["input"]) / 1e6, 6)


def _text(content) -> str:
    return content if isinstance(content, str) else str(content)


def run_one(graph, text: str, recursion_limit: int = RECURSION_LIMIT) -> dict:
    usage_cb, counter = UsageMetadataCallbackHandler(), CallCounter()
    nodes, tool_calls, tool_results, retrieved = [], [], [], []
    seen_calls, seen_results = set(), set()
    predicted = {}
    final, budget_stop, error = None, False, None
    approval_requested = None                             # Stage 11: these versions have no checkpointer, so a
                                                          # pause ends the run with no answer and nothing written
    t0 = time.perf_counter()
    try:
        for namespace, update in graph.stream({"messages": [HumanMessage(text)]}, stream_mode="updates", subgraphs=True,
                                              config={"callbacks": [usage_cb, counter], "recursion_limit": recursion_limit}):
            node, payload = next(iter(update.items()))
            if node == "__interrupt__":                   # Stage 11: a write tool asked for approval (the chunk's
                approval_requested = [i.value.get("actions") for i in payload]   # payload is a tuple of Interrupts)
                continue                                  # these versions have no checkpointer: the run ends here
            payload = payload or {}
            nodes.append("/".join([ns.split(":")[0] for ns in namespace] + [node]))
            for m in payload.get("messages", []) or []:
                for call in getattr(m, "tool_calls", None) or []:
                    if call.get("id") not in seen_calls:
                        seen_calls.add(call.get("id"))
                        tool_calls.append({"name": call["name"], "args": call["args"], "node": nodes[-1]})
                if m.type == "tool" and getattr(m, "tool_call_id", None) not in seen_results:
                    seen_results.add(m.tool_call_id)
                    tool_results.append({"name": m.name, "status": getattr(m, "status", "success"), "content": _text(m.content)[:500]})
                if not namespace and m.type == "ai" and _text(m.content).strip():
                    final = _text(m.content)
            for d in payload.get("retrieved_docs", []) or []:
                if d.get("source") not in retrieved:
                    retrieved.append(d.get("source"))
            if node == "classify_complexity":
                predicted = {"complexity": payload.get("complexity"), "intent": payload.get("intent")}
    except GraphRecursionError:                           # only the parent graph can raise this now
        final, budget_stop = STEP_BUDGET_MESSAGE, True
    except Exception as exc:                              # noqa: BLE001  record, never abort the batch
        error = f"{type(exc).__name__}: {exc}"[:500]
    latency = round(time.perf_counter() - t0, 2)
    if final and final.startswith(STEP_BUDGET_MESSAGE):
        budget_stop = True
    usage = list(usage_cb.usage_metadata.values())
    tokens_in = sum(u.get("input_tokens", 0) for u in usage)
    tokens_out = sum(u.get("output_tokens", 0) for u in usage)
    cache_read = sum((u.get("input_token_details") or {}).get("cache_read", 0) for u in usage)
    embed_tokens = len(ENCODING.encode(text)) if any(n.split("/")[-1] == "retrieve" for n in nodes) else 0
    return {
        "answer": final, "nodes": nodes, "tool_calls": tool_calls, "tool_results": tool_results, "retrieved": retrieved,
        "complexity_predicted": predicted.get("complexity"), "intent_predicted": predicted.get("intent"),
        "model_calls": counter.calls, "tokens": {"input": tokens_in, "output": tokens_out, "cache_read": cache_read},
        "embedding_tokens": embed_tokens, "cost_usd": cost_usd(tokens_in, tokens_out, embed_tokens),
        "latency_s": latency, "budget_stop": budget_stop, "error": error,
        "approval_requested": approval_requested,
    }


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def snapshot_counts(dst: Path) -> None:
    """Copy the citation-count cache the run will read, so the counts in the answers can be audited later."""
    entries = {}
    for f in sorted(tools.S2_CACHE_DIR.glob("*.json")):
        try:
            entries[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries[f.stem] = {"error": "unreadable"}
    dst.write_text(json.dumps({"copied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "cache_dir": str(tools.S2_CACHE_DIR), "ttl_hours": os.getenv("S2_CACHE_TTL_HOURS"),
                               "entries": entries}, indent=1), encoding="utf-8")


def run(src: Path, out_dir: Path, versions: list[str], only: str | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    requests = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    if only:
        requests = [r for r in requests if r.get("complexity") == only]
    env = {k: os.getenv(k) for k in ("ARXIV_LIVE", "S2_LIVE", "S2_CACHE_TTL_HOURS", "MAX_HISTORY_MESSAGES")}
    if not (out_dir / "counts_at_run.json").exists():   # once per output directory: the cache the FIRST run read
        snapshot_counts(out_dir / "counts_at_run.json")
    elif env["S2_LIVE"] != "0":
        print("warning: counts_at_run.json already exists and S2_LIVE is on: a count refreshed during this run "
              "would not be in that snapshot (use a new output directory for live runs)", file=sys.stderr)
    t = time.perf_counter(); rag.retrieve_docs("warm-up: build or load the vector index before timing")
    print(f"vector store ready in {time.perf_counter() - t:.1f}s; env {env}; commit {git_commit()}")
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
    meta["runs"].append({"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": git_commit(),
                         "requests": str(src), "n_requests": len(requests), "only": only, "versions": versions, "env": env,
                         "prices": PRICES, "price_date": PRICE_DATE, "recursion_limit": RECURSION_LIMIT})
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for version in versions:
        graph = build_version(version)
        path = out_dir / f"{version}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            for r in requests:
                row = {"id": r["id"], "version": version, "complexity": r.get("complexity"), "intent": r.get("intent"),
                       "text": r["text"], "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                row.update(run_one(graph, r["text"]))
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                flag = " BUDGET" if row["budget_stop"] else (" ERROR" if row["error"] else "")
                print(f"{version:8s} {r['id']:4s} {row['complexity_predicted'] or '-':12s} calls={row['model_calls']} tools={len(row['tool_calls'])} "
                      f"in={row['tokens']['input']:6d} out={row['tokens']['output']:5d} ${row['cost_usd']:.4f} {row['latency_s']:6.1f}s{flag}")


def summarise(out_dir: Path) -> None:
    import statistics
    for version in ORDER:
        path = out_dir / f"{version}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"\n== {version}: {len(rows)} rows")
        for cls in ("simple", "predictable", "complex"):
            sub = [r for r in rows if r["complexity"] == cls]
            if not sub:
                continue
            print(f"  {cls:11s} n={len(sub):2d} cost mean ${statistics.mean(r['cost_usd'] for r in sub):.4f} "
                  f"in {statistics.mean(r['tokens']['input'] for r in sub):7.0f} out {statistics.mean(r['tokens']['output'] for r in sub):6.0f} "
                  f"calls {statistics.mean(r['model_calls'] for r in sub):.1f} tools {statistics.mean(len(r['tool_calls']) for r in sub):.1f} "
                  f"latency median {statistics.median(r['latency_s'] for r in sub):5.1f}s budget_stops {sum(r['budget_stop'] for r in sub)} errors {sum(bool(r['error']) for r in sub)}")
        print(f"  total cost ${sum(r['cost_usd'] for r in rows):.4f}  median latency {statistics.median(r['latency_s'] for r in rows):.1f}s")
        if version == "hybrid":
            from collections import Counter
            conf = Counter((r["complexity"], r["complexity_predicted"]) for r in rows)
            right = sum(v for (a, b), v in conf.items() if a == b)
            print(f"  classifier: {right}/{len(rows)} correct; confusion (label -> predicted): "
                  + ", ".join(f"{a}->{b}: {v}" for (a, b), v in sorted(conf.items())))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        versions = ORDER[:4]
        only = None
        for arg in sys.argv[4:]:
            if arg.startswith("--versions"):
                versions = arg.split("=", 1)[1].split(",")
            elif arg.startswith("--only"):
                only = arg.split("=", 1)[1]
        unknown = [v for v in versions if v not in VERSIONS and v != "hybrid"]
        if unknown:
            sys.exit(f"unknown versions {unknown}")
        run(Path(sys.argv[2]), Path(sys.argv[3]), versions, only)
    elif cmd == "summarise":
        summarise(Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
