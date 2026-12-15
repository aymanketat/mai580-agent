"""Stage 12: tracing and run logs.

Monitoring works at two levels (tutorial, Stage 12):

Live      graph.stream(..., stream_mode=["updates", "custom", "values"]) yields events while the
          graph runs: "updates" gives each node's state change (subgraphs included), "custom" gives
          whatever a node or tool emits with emit() (which wraps get_stream_writer()), "values" the
          state after each step.
Persistent run_traced() runs one request and appends one JSON line to a trace log, which
          eval/summary.py reads and Stages 13 and 16 need. LangSmith tracing needs no code: set
          LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env (see .env.example).

One line per run holds: run_id, start time, thread and user ids, the request, the nodes in the
order they finished with their wall time, every model call and tool call attributed to the node
that made it (from a callback handler: a structured-output call such as the classifier writes no
message to the state, so counting messages would miss it), custom events, token totals, latency,
cost (cached input tokens at the cached price, the rest at list price), the route, the status
(ok / interrupted / budget / error / aborted) and the answer. A run that failed also names the node
that raised (read from the checkpoint: the stream carries no update for it) and the nodes left to run.

What is never written: the API key (this module never reads it; key-shaped strings that appear
in a request, an answer or tool arguments are masked), the system prompts, the profile contents,
the retrieved passages (only their ids) and tool results beyond TEXT_LIMIT characters. The log is
a record of what happened, not a store of what was said to the model (reflection 2 and Stage 14).
"""
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.config import get_stream_writer
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from app.state import RECURSION_LIMIT                  # app.state builds no model; app.graph would

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = ROOT / "eval" / "traces.jsonl"      # TRACE_LOG in the environment overrides it

# USD per 1M tokens, OpenAI model pages read on PRICE_DATE (the Stage 10 experiment used the same).
PRICES = {"gpt-4.1-mini": {"input": 0.40, "cached_input": 0.10, "output": 1.60},
          "gpt-4.1": {"input": 2.00, "cached_input": 0.50, "output": 8.00}}       # Stage 15: the validator's model
PRICE_DATE = "2026-12-14"
PRICE_PER_1M = PRICES["gpt-4.1-mini"]             # the tutorial's name for it
DEFAULT_MODEL = "gpt-4.1-mini"
TEXT_LIMIT = 300                                  # tool results and event details are cut here
STATUSES = ("ok", "interrupted", "budget", "error", "aborted")
ARCHITECTURES = ("direct_answer", "workflow", "agent", "plan_execute")   # the Stage 10 routes, as node names

# Key-shaped strings: a known prefix, its separator, then 12+ key characters (the separator is required,
# so an ordinary word that starts with "sk" is left alone); AWS access keys are AKIA + 16 characters.
_KEY = re.compile(r"\b(?:(sk|ghp|github_pat|lsv2_pt|lsv2_sk)[-_][A-Za-z0-9_\-]{12,}|(AKIA)[A-Z0-9]{16})")


def trace_log_path() -> Path:
    return Path(os.getenv("TRACE_LOG") or DEFAULT_LOG)


def redact(text: str) -> str:
    """Mask anything shaped like an API key or token."""
    return _KEY.sub(lambda m: (m.group(1) or m.group(2)) + "-[redacted]", text)


def clip(text, limit: int = TEXT_LIMIT) -> str:
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} more]"


def price_model() -> str | None:
    """The model the prices apply to: OPENAI_MODEL (app/llm.py builds the model from it) when it is in
    PRICES, else None: a run of a model with no known price gets cost None, not a wrong number."""
    name = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    return name if name in PRICES else None


def priced_name(model: str | None) -> str | None:
    """Stage 15: the PRICES key for a model name as the API reports it ('gpt-4.1-2025-04-14' -> 'gpt-4.1'): the
    longest key the name starts with, so 'gpt-4.1-mini-...' is never priced as 'gpt-4.1'."""
    if not model:
        return None
    keys = [k for k in PRICES if model == k or model.startswith(k + "-")]
    return max(keys, key=len) if keys else None


def cost_usd(tokens_in: int, tokens_out: int, cache_read: int = 0, model: str | None = None) -> float | None:
    """USD for one run or call: cached input tokens at the cached price, the other input tokens and
    the output at list price. model defaults to price_model(); None when no price is known."""
    table = PRICES.get((priced_name(model) or model) if model else (price_model() or ""))
    if table is None:
        return None
    cache_read = min(cache_read or 0, tokens_in)
    return round(((tokens_in - cache_read) * table["input"] + cache_read * table["cached_input"]
                  + tokens_out * table["output"]) / 1e6, 6)


def calls_cost(llm_calls: list[dict]) -> float | None:
    """USD of a list of recorded model calls, each at its own model's price (a call without a model name, as from a
    test stub, at price_model()'s); None if any call's model has no known price."""
    if not llm_calls:                                     # no call: 0.0, or None when the model has no known price
        return cost_usd(0, 0, 0)
    total = 0.0
    for c in llm_calls:
        cost = cost_usd(c.get("tokens_in") or 0, c.get("tokens_out") or 0, c.get("cache_read") or 0, model=c.get("model"))
        if cost is None:
            return None
        total += cost
    return round(total, 6)


def emit(event: dict) -> bool:
    """Send a custom event to the running graph's stream (stream_mode "custom"); run_traced records
    it with a timestamp. Outside a graph run (a tool called directly, a unit test) there is no
    stream: the event is dropped and False is returned, so callers never need to check."""
    try:
        writer = get_stream_writer()
    except RuntimeError:                              # "Called get_config outside of a runnable context"
        return False
    writer(dict(event))
    return True


# ---------------------------------------------------------------- callbacks: model and tool calls per node
def _tool_output_error(output) -> str | None:
    """The error a tool reported, if any: ToolNode marks raised exceptions status='error'; the
    project's tools return {"error": ...} with status 'success' (Stage 5)."""
    if isinstance(output, ToolMessage):
        if getattr(output, "status", "success") == "error":
            return clip(output.content)
        text = output.content if isinstance(output.content, str) else json.dumps(output.content, default=str)
    elif isinstance(output, dict):
        text = json.dumps(output, default=str)
    else:
        text = str(output)
    try:
        payload = json.loads(text)
    except ValueError:
        return None
    if isinstance(payload, dict) and "error" in payload:
        return clip(f"{payload.get('error')}: {payload.get('detail', '')}".strip(": "))
    return None


class TraceCallbacks(BaseCallbackHandler):
    """Records every chat-model call and every tool call with the graph node that made it (LangGraph
    puts the node name in the run metadata), its latency and, for model calls, its tokens."""

    def __init__(self):
        self.llm_calls: list[dict] = []
        self.tool_runs: list[dict] = []
        self._open: dict = {}

    @staticmethod
    def _node(metadata) -> str | None:
        """The node path as run_traced names it ('agent/agent' for the loop's agent node): LangGraph puts
        the node name and its checkpoint namespace ('agent:<id>|agent:<id>') in the run metadata."""
        metadata = metadata or {}
        ns = metadata.get("langgraph_checkpoint_ns") or ""
        parts = [part.split(":")[0] for part in ns.split("|") if part]
        if parts:
            return "/".join(parts)
        return metadata.get("langgraph_node")

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        self._open[run_id] = {"node": self._node(metadata), "start": time.perf_counter()}

    def on_llm_start(self, serialized, prompts, *, run_id, metadata=None, **kwargs):
        self._open[run_id] = {"node": self._node(metadata), "start": time.perf_counter()}

    def on_llm_end(self, response, *, run_id, **kwargs):
        info = self._open.pop(run_id, None) or {}
        usage = {}
        try:
            usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
        except (IndexError, AttributeError):
            pass
        if not usage and isinstance(getattr(response, "llm_output", None), dict):
            raw = response.llm_output.get("token_usage") or {}
            usage = {"input_tokens": raw.get("prompt_tokens", 0), "output_tokens": raw.get("completion_tokens", 0)}
        model = None                                  # Stage 15: the calls of one run may use different models
        try:
            model = (response.generations[0][0].message.response_metadata or {}).get("model_name")
        except (IndexError, AttributeError):
            pass
        if not model and isinstance(getattr(response, "llm_output", None), dict):
            model = response.llm_output.get("model_name")
        self.llm_calls.append({
            "node": info.get("node"), "model": model,
            "tokens_in": int(usage.get("input_tokens", 0) or 0),
            "tokens_out": int(usage.get("output_tokens", 0) or 0),
            "cache_read": int((usage.get("input_token_details") or {}).get("cache_read", 0) or 0),
            "latency_s": round(time.perf_counter() - info["start"], 3) if "start" in info else None,
        })

    def on_llm_error(self, error, *, run_id, **kwargs):
        info = self._open.pop(run_id, None) or {}
        self.llm_calls.append({"node": info.get("node"), "tokens_in": 0, "tokens_out": 0, "cache_read": 0,
                               "latency_s": round(time.perf_counter() - info["start"], 3) if "start" in info else None,
                               "error": clip(f"{type(error).__name__}: {error}", 200)})

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, inputs=None, **kwargs):
        name = (serialized or {}).get("name") or kwargs.get("name")
        self._open[run_id] = {"name": name, "node": self._node(metadata), "start": time.perf_counter()}

    def on_tool_end(self, output, *, run_id, **kwargs):
        info = self._open.pop(run_id, None)
        if info is None:
            return
        error = _tool_output_error(output)
        self.tool_runs.append({"name": info["name"], "node": info["node"],
                               "latency_s": round(time.perf_counter() - info["start"], 3),
                               "status": "error" if error else "ok", "error": error})

    def on_tool_error(self, error, *, run_id, **kwargs):
        info = self._open.pop(run_id, None)
        if info is None:
            return
        self.tool_runs.append({"name": info["name"], "node": info["node"],
                               "latency_s": round(time.perf_counter() - info["start"], 3),
                               "status": "raised", "error": clip(f"{type(error).__name__}: {error}", 200)})


# ---------------------------------------------------------------- the traced run
def _describe_input(inputs) -> tuple[str, str]:
    """(kind, text) for the log: a new request, an approval decision, or finishing an unfinished turn."""
    if isinstance(inputs, Command):
        decision = inputs.resume
        if isinstance(decision, dict):                # the approval node's shape: {"action": ..., "reason": ...}
            text = str(decision.get("action", "?"))
            if decision.get("reason"):
                text += f": {decision['reason']}"
            return "resume", text
        return "resume", str(decision)
    if inputs is None:
        return "continue", ""
    messages = (inputs or {}).get("messages") or []
    last = messages[-1] if messages else None
    content = getattr(last, "content", last)
    return "request", content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


def _path(namespace: tuple, node: str) -> str:
    """'agent/tools' for the tools node of the agent subgraph (namespace entries are 'node:task-id')."""
    return "/".join([ns.split(":")[0] for ns in namespace] + [node])


def _final_state(graph, config, last_values: dict | None) -> dict:
    """The state after the run: from the checkpoint when the graph has one, else the last 'values'
    chunk of the root graph."""
    try:
        return graph.get_state(config).values
    except ValueError:                                # "No checkpointer set"
        return last_values or {}


def _snapshot(graph, config):
    """The checkpoint after the run with the subgraphs' checkpoints; None without a checkpointer."""
    try:
        return graph.get_state(config, subgraphs=True)
    except ValueError:
        return None


def _failed_tasks(snapshot, prefix: str = "") -> list[dict]:
    """The tasks of a checkpoint that ended in an error, as node paths, deepest first ('agent/agent'
    when the loop's agent node raised inside the agent wrapper). The stream of a run that raises
    carries no update for the node that raised, so its name can only come from here."""
    out = []
    for task in getattr(snapshot, "tasks", None) or ():
        name = prefix + str(getattr(task, "name", "?"))
        inner_state = getattr(task, "state", None)
        inner = _failed_tasks(inner_state, name + "/") if hasattr(inner_state, "tasks") else []
        if inner:
            out.extend(inner)
        elif getattr(task, "error", None) is not None:
            out.append({"node": name, "error": clip(f"{type(task.error).__name__}: {task.error}", 200)})
    return out


def _message_text(message) -> str | None:
    """The text of a message whose content is a string or a list of content blocks; None when empty."""
    content = getattr(message, "content", None)
    if isinstance(content, list):
        content = "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    return content if isinstance(content, str) and content else None


def run_traced(graph, inputs, config: dict, context=None, log=None, extra: dict | None = None) -> dict:
    """Run one request through the graph and append one JSON line to the trace log.

    inputs   {"messages": [...]} for a new request; Command(resume=decision) for an approval
             decision (Stage 11); None to finish an unfinished turn.
    config   must carry configurable.thread_id when the graph has a checkpointer; recursion_limit
             defaults to the project's RECURSION_LIMIT.
    extra     fields merged into the record (an experiment's request id and labels).
    Returns the run record. It never raises for a graph error: the record's status is "error"
    (the exception text in "error", the node that raised in "failed_node" when the graph has a
    checkpointer, the nodes left to run in "next"), "budget" when the step budget ran out,
    "interrupted" when the graph paused for an approval ("interrupt" holds the request), else "ok".
    A KeyboardInterrupt is logged with status "aborted" and then raised again. The returned record
    carries the full answer; the log line is the same record (texts redacted of key-shaped strings).
    """
    if "recursion_limit" not in config:
        config = {**config, "recursion_limit": RECURSION_LIMIT}
    callbacks = TraceCallbacks()
    config = {**config, "callbacks": list(config.get("callbacks") or []) + [callbacks]}
    kind, text = _describe_input(inputs)
    run = {
        "run_id": str(uuid.uuid4()),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thread_id": (config.get("configurable") or {}).get("thread_id"),
        "user_id": getattr(context, "user_id", None),
        "kind": kind, "input": text,
        "nodes": [], "tool_calls": [], "events": [],
        "status": "ok", "error": None, "interrupt": None, "failed_node": None, "next": [],
        **(extra or {}),
    }
    seen_calls: set = set()
    last_values = None
    reraise = None
    start = time.perf_counter()
    last_end = 0.0
    try:
        for namespace, mode, chunk in graph.stream(inputs, config, context=context,
                                                    stream_mode=["updates", "custom", "values"], subgraphs=True):
            now = round(time.perf_counter() - start, 3)
            if mode == "custom":
                run["events"].append({"t": now, **(chunk if isinstance(chunk, dict) else {"value": chunk})})
                continue
            if mode == "values":
                if not namespace:
                    last_values = chunk
                continue
            for node, update in chunk.items():
                if node == "__interrupt__":
                    run["status"] = "interrupted"
                    if run["interrupt"] is None:      # a subgraph's pause arrives twice (its namespace, then the root)
                        run["interrupt"] = update[0].value if update else None
                    continue
                path = _path(namespace, node)
                run["nodes"].append({"node": path, "end_s": now, "dt_s": round(now - last_end, 3)})
                last_end = now
                if any(n["node"].startswith(path + "/") for n in run["nodes"][:-1]):
                    continue    # a wrapper or subgraph node: its inner nodes recorded this run's calls above, and on a
                                # resume its update also carries the message that paused the run (that run recorded it)
                messages = (update or {}).get("messages", []) if isinstance(update, dict) else []
                for m in messages or []:
                    for i, call in enumerate(getattr(m, "tool_calls", None) or []):
                        key = (m.id, i) if getattr(m, "id", None) else None   # the same message seen twice is recorded once
                        if key is not None:
                            if key in seen_calls:
                                continue
                            seen_calls.add(key)
                        run["tool_calls"].append({"name": call["name"], "args": call["args"], "node": path})
    except GraphRecursionError as exc:
        run["status"], run["error"] = "budget", repr(exc)
    except KeyboardInterrupt as exc:                  # Ctrl-C in the chat loop: log the aborted run, then let it through
        run["status"], run["error"], reraise = "aborted", "KeyboardInterrupt", exc
    except Exception as exc:                          # noqa: BLE001  the record is the point
        run["status"], run["error"] = "error", f"{type(exc).__name__}: {exc}"
    run["latency_s"] = round(time.perf_counter() - start, 3)

    run["llm_calls"] = callbacks.llm_calls
    run["tool_runs"] = callbacks.tool_runs
    run["tokens_in"] = sum(c["tokens_in"] for c in callbacks.llm_calls)
    run["tokens_out"] = sum(c["tokens_out"] for c in callbacks.llm_calls)
    run["cache_read"] = sum(c["cache_read"] for c in callbacks.llm_calls)
    run["price_model"] = price_model()
    run["cost_usd"] = calls_cost(callbacks.llm_calls)     # Stage 15: each call at its own model's price
    run["node_stats"] = node_stats(run)

    state = _final_state(graph, config, last_values)
    if run["status"] in ("error", "budget", "aborted"):
        snapshot = _snapshot(graph, config)
        failed = _failed_tasks(snapshot)
        run["failed_node"] = failed[0]["node"] if failed else None
        run["next"] = list(getattr(snapshot, "next", None) or ())
    # the route is known from the first node of an architecture that finished, or from the node that
    # raised or was next, so a run that paused or failed inside an architecture still names it
    def arch(name):
        head = (name or "").split("/")[0]
        return head if head in ARCHITECTURES else None
    architecture = next((arch(n["node"]) for n in run["nodes"] if arch(n["node"])), None) \
        or arch(run["failed_node"]) or next((arch(n) for n in run["next"] if arch(n)), None)
    run["route"] = {"intent": state.get("intent"), "complexity": state.get("complexity"), "architecture": architecture}
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    run["answer"] = _message_text(last) if isinstance(last, AIMessage) and run["status"] in ("ok", "budget") else None

    write_trace(run, log)
    if reraise is not None:
        raise reraise
    return run


def node_stats(run: dict) -> dict:
    """Per node: how often it ran, its wall time, and the model calls and tokens attributed to it."""
    stats: dict = {}
    for n in run["nodes"]:
        s = stats.setdefault(n["node"], {"runs": 0, "time_s": 0.0, "llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "tool_runs": 0})
        s["runs"] += 1
        s["time_s"] = round(s["time_s"] + n["dt_s"], 3)
    for c in run.get("llm_calls", []):                    # the callbacks name the node by the same path
        s = stats.setdefault(c["node"] or "?", {"runs": 0, "time_s": 0.0, "llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "tool_runs": 0})
        s["llm_calls"] += 1
        s["tokens_in"] += c["tokens_in"]
        s["tokens_out"] += c["tokens_out"]
    for t in run.get("tool_runs", []):
        s = stats.setdefault(t["node"] or "?", {"runs": 0, "time_s": 0.0, "llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "tool_runs": 0})
        s["tool_runs"] += 1
    return stats


def _redacted(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: _redacted(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redacted(v) for v in value]
    return value


def write_trace(run: dict, log=None) -> Path:
    """Append the record as one JSON line (UTF-8, key-shaped strings masked). The interrupt is
    reduced to the actions shown to the human."""
    path = Path(log) if log else trace_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = dict(run)
    if line.get("interrupt"):
        line["interrupt"] = {"actions": (run["interrupt"] or {}).get("actions")}
    line = _redacted(line)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
    return path


def read_traces(path) -> list[dict]:
    """Every record in a trace log; damaged lines are skipped and counted under 'skipped'."""
    rows = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw))
        except ValueError:
            rows.append({"_damaged": True})
    return rows


# ---------------------------------------------------------------- the summary (eval/summary.py prints it)
def _percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100) of a non-empty list."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(1, int(round(p / 100 * len(ordered) + 0.4999)))   # ceil(p/100 * n), at least 1
    return ordered[min(k, len(ordered)) - 1]


def _cost_of(record: dict) -> float | None:
    """The cost of a record at the prices of PRICE_DATE, cached input at the cached price, recomputed
    from its token counts (records written before the cached price was applied charged every input
    token at list price); a record without a cache_read count keeps its recorded cost. Stage 15: a record whose calls
    carry their model is priced per call and model."""
    if any("model" in c for c in record.get("llm_calls") or []):
        return calls_cost(record["llm_calls"])
    if "cache_read" not in record:
        return record.get("cost_usd")
    model = record["price_model"] if "price_model" in record else DEFAULT_MODEL   # older records: the project's model
    if model is None:
        return None
    return cost_usd(record.get("tokens_in") or 0, record.get("tokens_out") or 0, record.get("cache_read") or 0, model=model)


def summarise(rows: list[dict], top: int = 3) -> dict:
    """The numbers the tutorial asks for (runs, error rate, p50/p95 latency, mean cost, top tools,
    route distribution) and the three the experiment asks for: the slowest node, the most expensive
    request and the failures, each found from the records alone.

    A failure is a run with status budget or error. An interrupted run is a pause and an aborted one
    was stopped by the user: both are counted under their status, not as failures. Counted and listed
    separately: runs whose tools reported an error while the run completed, and runs the loop's own
    budget stopped (a budget_exhausted event; the run completes with the fallback message). Costs are
    recomputed from the token counts (see _cost_of); the recorded costs are summed beside them."""
    rows = [r for r in rows if not r.get("_damaged")]
    n = len(rows)
    if n == 0:
        return {"runs": 0}
    failed = [r for r in rows if r.get("status") in ("budget", "error")]
    tool_error_runs = [r for r in rows if any(t.get("status") != "ok" for t in r.get("tool_runs", []))]
    budget_runs = [r for r in rows if any(e.get("event") == "budget_exhausted" for e in r.get("events", []))]
    latencies = [r.get("latency_s") or 0.0 for r in rows]
    priced = [_cost_of(r) for r in rows]
    unpriced = sum(1 for c in priced if c is None)
    costs = [c or 0.0 for c in priced]
    tools: dict = {}
    for r in rows:
        for c in r.get("tool_calls", []):
            tools[c["name"]] = tools.get(c["name"], 0) + 1
    routes: dict = {}
    intents: dict = {}
    for r in rows:
        route = (r.get("route") or {}).get("architecture") or "?"
        routes[route] = routes.get(route, 0) + 1
        intent = (r.get("route") or {}).get("intent") or "?"
        intents[intent] = intents.get(intent, 0) + 1
    # nodes: wall time per node across runs (sum, mean per execution, max single execution)
    nodes: dict = {}
    for r in rows:
        for node in r.get("nodes", []):
            s = nodes.setdefault(node["node"], {"runs": 0, "time_s": 0.0, "max_s": 0.0, "max_run": None})
            s["runs"] += 1
            s["time_s"] = round(s["time_s"] + node["dt_s"], 3)
            if node["dt_s"] > s["max_s"]:
                s["max_s"], s["max_run"] = node["dt_s"], r.get("run_id")
    for s in nodes.values():
        s["mean_s"] = round(s["time_s"] / s["runs"], 3)
    slowest_total = max(nodes.items(), key=lambda kv: kv[1]["time_s"]) if nodes else None
    slowest_single = max(nodes.items(), key=lambda kv: kv[1]["max_s"]) if nodes else None
    dearest, dearest_cost = max(zip(rows, costs), key=lambda rc: rc[1])

    def llm_errors(r):
        return [{"node": c.get("node"), "error": c.get("error")} for c in r.get("llm_calls", []) if c.get("error")]

    return {
        "runs": n,
        "errors": len(failed),
        "error_rate": round(len(failed) / n, 3),
        "runs_with_tool_errors": len(tool_error_runs),
        "runs_with_budget_stop": len(budget_runs),
        "status_counts": {s: sum(1 for r in rows if r.get("status") == s) for s in STATUSES if any(r.get("status") == s for r in rows)},
        "latency_p50_s": _percentile(latencies, 50),
        "latency_p95_s": _percentile(latencies, 95),
        "cost_mean_usd": round(sum(costs) / n, 6),
        "cost_total_usd": round(sum(costs), 6),
        "cost_recorded_total_usd": round(sum(r.get("cost_usd") or 0.0 for r in rows), 6),
        "unpriced_runs": unpriced,
        "tokens_in_total": sum(r.get("tokens_in", 0) or 0 for r in rows),
        "tokens_out_total": sum(r.get("tokens_out", 0) or 0 for r in rows),
        "cache_read_total": sum(r.get("cache_read", 0) or 0 for r in rows),
        "top_tools": sorted(tools.items(), key=lambda kv: (-kv[1], kv[0]))[:top],
        "routes": routes,
        "intents": intents,
        "nodes": nodes,
        "slowest_node_total": {"node": slowest_total[0], **slowest_total[1]} if slowest_total else None,
        "slowest_node_single": {"node": slowest_single[0], **slowest_single[1]} if slowest_single else None,
        "most_expensive": {"run_id": dearest.get("run_id"), "input": dearest.get("input"), "cost_usd": dearest_cost,
                           "cost_recorded_usd": dearest.get("cost_usd"),
                           "tokens_in": dearest.get("tokens_in"), "tokens_out": dearest.get("tokens_out"),
                           "llm_calls": len(dearest.get("llm_calls", [])), "route": dearest.get("route"),
                           "tool_calls": [c["name"] for c in dearest.get("tool_calls", [])]},
        "failures": [{"run_id": r.get("run_id"), "status": r.get("status"), "input": r.get("input"), "error": r.get("error"),
                      "failed_node": r.get("failed_node"), "next": r.get("next"),
                      "last_node": (r.get("nodes") or [{}])[-1].get("node"), "route": r.get("route"),
                      "llm_errors": llm_errors(r),
                      "events": [e for e in r.get("events", []) if e.get("event") not in ("retrieval",)][-5:],
                      "tool_errors": [t for t in r.get("tool_runs", []) if t.get("status") != "ok"]}
                     for r in failed],
        "tool_failures": [{"run_id": r.get("run_id"), "input": r.get("input"), "route": r.get("route"),
                           "tool_errors": [t for t in r.get("tool_runs", []) if t.get("status") != "ok"]}
                          for r in tool_error_runs],
        "budget_stops": [{"run_id": r.get("run_id"), "input": r.get("input"), "route": r.get("route"),
                          "events": [e for e in r.get("events", []) if e.get("event") == "budget_exhausted"],
                          "last_node": (r.get("nodes") or [{}])[-1].get("node")}
                         for r in budget_runs],
    }


def format_summary(s: dict) -> str:
    if s.get("runs", 0) == 0:
        return "no runs in the log"
    lines = [
        f"runs: {s['runs']}   errors: {s['errors']} (error rate {s['error_rate']:.1%}; statuses {s['status_counts']}; "
        f"runs with a tool error: {s['runs_with_tool_errors']}; runs stopped by the loop budget: {s['runs_with_budget_stop']})",
        f"latency: p50 {s['latency_p50_s']:.2f}s   p95 {s['latency_p95_s']:.2f}s",
        f"cost: mean ${s['cost_mean_usd']:.5f}   total ${s['cost_total_usd']:.4f}   (prices of {PRICE_DATE}, cached input at the "
        f"cached price; as recorded in the log: total ${s['cost_recorded_total_usd']:.4f}"
        + (f"; {s['unpriced_runs']} run(s) of a model without a known price" if s["unpriced_runs"] else "") + ")",
        f"tokens in/out {s['tokens_in_total']} / {s['tokens_out_total']}   (cached input {s['cache_read_total']})",
        "top tools: " + (", ".join(f"{name} x{count}" for name, count in s["top_tools"]) or "none"),
        "routes: " + ", ".join(f"{k} {v}" for k, v in sorted(s["routes"].items(), key=lambda kv: -kv[1])),
        "intents: " + ", ".join(f"{k} {v}" for k, v in sorted(s["intents"].items(), key=lambda kv: -kv[1])),
        "",
        "nodes (wall time; one line per node path):",
    ]
    for name, st in sorted(s["nodes"].items(), key=lambda kv: -kv[1]["time_s"]):
        lines.append(f"  {name:28s} runs {st['runs']:4d}   total {st['time_s']:8.2f}s   mean {st['mean_s']:6.2f}s   max {st['max_s']:6.2f}s")
    st = s["slowest_node_single"]
    if st:
        lines += ["", f"slowest node (single execution): {st['node']} {st['max_s']:.2f}s in run {st['max_run']}",
                  f"slowest node (total over the log): {s['slowest_node_total']['node']} {s['slowest_node_total']['time_s']:.2f}s"]
    else:
        lines += ["", "no node finished in any run"]
    d = s["most_expensive"]
    lines += ["", f"most expensive request: ${(d['cost_usd'] or 0):.5f} ({d['tokens_in']} in / {d['tokens_out']} out, "
                  f"{d['llm_calls']} model calls, route {d['route']}, tools {d['tool_calls']})",
              f"  run {d['run_id']}: {clip(d['input'] or '', 160)}"]
    lines.append("")
    lines.append(f"failures: {len(s['failures'])}")
    for f in s["failures"]:
        lines.append(f"  [{f['status']}] run {f['run_id']} route {f['route']}")
        lines.append(f"    request: {clip(f['input'] or '', 160)}")
        if f.get("failed_node"):
            lines.append(f"    failed node: {f['failed_node']}   (last finished node {f['last_node']}; next {f.get('next')})")
        else:
            lines.append(f"    failed node: not in the record; last finished node {f['last_node']}"
                         + (f"; next {f['next']}" if f.get("next") else ""))
        if f["error"]:
            lines.append(f"    error: {clip(f['error'], 200)}")
        for c in f.get("llm_errors", []):
            lines.append(f"    model call in {c['node']}: {clip(c['error'] or '', 200)}")
        for t in f["tool_errors"]:
            lines.append(f"    tool {t['name']} ({t['status']}): {t.get('error')}")
        for e in f["events"]:
            lines.append(f"    event @{e.get('t')}s: {clip({k: v for k, v in e.items() if k != 't'}, 200)}")
    lines.append(f"runs with a tool error (the run completed): {len(s['tool_failures'])}")
    for f in s["tool_failures"]:
        lines.append(f"  run {f['run_id']} route {f['route']}")
        lines.append(f"    request: {clip(f['input'] or '', 160)}")
        for t in f["tool_errors"]:
            lines.append(f"    tool {t['name']} ({t['status']}): {t.get('error')}")
    lines.append(f"runs stopped by the loop budget (the run completed with the fallback message): {len(s['budget_stops'])}")
    for b in s["budget_stops"]:
        lines.append(f"  run {b['run_id']} route {b['route']} last node {b['last_node']}")
        lines.append(f"    request: {clip(b['input'] or '', 160)}")
        for e in b["events"]:
            lines.append(f"    event @{e.get('t')}s: {clip({k: v for k, v in e.items() if k != 't'}, 200)}")
    return "\n".join(lines)
