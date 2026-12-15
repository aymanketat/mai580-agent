"""Stage 12: the Stage 10 hybrid run and the Stage 12 traced run on the same 30 requests, from the recorded files.

    python scripts/stage12_compare.py            # writes eval/results/stage12/compare_stage10.md
    python scripts/stage12_compare.py --check    # exit 1 if the file on disk differs from what the records give

Reads only existing records; makes no model call and changes no recorded file:
  eval/results/stage10/hybrid.jsonl     the headline Stage 10 hybrid run (COMPLEXITY_GUIDE v4, code 6e0a27a)
  eval/results/stage10/direct.jsonl     the single direct system of the same Stage 10 batch   } used only to derive the
  eval/results/stage10/workflow.jsonl   the single workflow system of the same Stage 10 batch } classifier's input there
  eval/results/stage10/meta.json        the Stage 10 run's environment
  eval/results/stage12/traces.jsonl     label run1: the Stage 12 traced run (code ac71386)
  eval/results/stage12/meta.json        the Stage 12 run's environment

The two runs are not a controlled comparison (different code, graph, flags, time and token scope; see the
"Configuration" section the script writes). Every figure is recomputed here from the records, and the script asserts
that the recomputation agrees with what each harness wrote (per-record cost, token sums, the Stage 12 summary's
latency percentiles and the Stage 10 note's token totals) before writing anything.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S10 = ROOT / "eval" / "results" / "stage10"
S12 = ROOT / "eval" / "results" / "stage12"
OUT = S12 / "compare_stage10.md"
LABEL = "run1"
# USD per 1M tokens, as both runs' meta.json record them (prices of 2026-12-14)
P_IN, P_CACHED, P_OUT, P_EMB = 0.40, 0.10, 1.60, 0.02
ANSWER_NODES = {"direct_answer/direct_answer", "workflow/grounded_answer"}
PROFILE_NODES = {"load_profile", "remember"}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile, as app.monitor._percentile: the ceil(p/100*n)-th smallest value."""
    ordered = sorted(values)
    return ordered[min(max(1, math.ceil(p / 100 * len(ordered))), len(ordered)) - 1]


def usd(tokens_in: int, tokens_out: int, cache_read: int = 0, embed: int = 0, cached_price: bool = False) -> float:
    cached = min(cache_read, tokens_in) if cached_price else 0
    return ((tokens_in - cached) * P_IN + cached * P_CACHED + tokens_out * P_OUT + embed * P_EMB) / 1e6


def n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def arch10(row: dict) -> str:
    return next(nd for nd in row["nodes"] if "/" not in nd and nd != "classify_complexity")


def build() -> str:
    hyb = load(S10 / "hybrid.jsonl")
    single = {v: {r["id"]: r for r in load(S10 / f"{v}.jsonl")} for v in ("direct", "workflow")}
    trc = {r["request_id"]: r for r in load(S12 / "traces.jsonl") if r.get("label") == LABEL}
    m10 = json.loads((S10 / "meta.json").read_text(encoding="utf-8"))["runs"][-1]
    m12 = next(r for r in json.loads((S12 / "meta.json").read_text(encoding="utf-8"))["runs"] if r["label"] == LABEL)
    ids = [r["id"] for r in hyb]
    assert len(ids) == 30 and sorted(ids) == sorted(trc), "the two runs must cover the same 30 requests"
    assert m10["versions"] == ["hybrid"] and "v4" in m10["note"]

    rows = []
    for a in hyb:
        b = trc[a["id"]]
        calls = b["llm_calls"]
        prof = [c for c in calls if c["node"] in PROFILE_NODES]
        core = [c for c in calls if c["node"] not in PROFILE_NODES]
        # --- consistency of each record with its own harness ---------------------------------------------------
        assert round(usd(a["tokens"]["input"], a["tokens"]["output"], embed=a["embedding_tokens"]), 6) == a["cost_usd"], a["id"]
        assert round(usd(b["tokens_in"], b["tokens_out"]), 6) == b["cost_usd"], a["id"]            # run1: list price
        assert sum(c["tokens_in"] for c in calls) == b["tokens_in"] and sum(c["tokens_out"] for c in calls) == b["tokens_out"]
        assert sum(c["cache_read"] for c in calls) == b["cache_read"]
        assert abs(sum(nd["dt_s"] for nd in b["nodes"]) - b["latency_s"]) < 0.01, a["id"]
        assert a["error"] is None and not a["budget_stop"] and b["status"] == "ok" and b["error"] is None
        assert not any("approval" in nd["node"] for nd in b["nodes"]) and b["interrupt"] is None
        arch_a, arch_b = arch10(a), b["route"]["architecture"]
        cls12 = next(c["tokens_in"] for c in calls if c["node"] == "classify_complexity")
        ans12 = [c["tokens_in"] for c in calls if c["node"] in ANSWER_NODES]
        base = single.get({"direct_answer": "direct", "workflow": "workflow"}.get(arch_a, ""), {}).get(a["id"])
        prof_dt = sum(nd["dt_s"] for nd in b["nodes"] if nd["node"] in PROFILE_NODES)
        rows.append({
            "id": a["id"], "cls": a["complexity"],
            "arch10": arch_a, "arch12": arch_b, "lvl10": a["complexity_predicted"], "lvl12": b["route"]["complexity"],
            "int10": a["intent_predicted"], "int12": b["route"]["intent"],
            "calls10": a["model_calls"], "calls12": len(calls), "calls12c": len(core),
            "in10": a["tokens"]["input"], "out10": a["tokens"]["output"], "cr10": a["tokens"]["cache_read"],
            "emb10": a["embedding_tokens"],
            "in12": b["tokens_in"], "out12": b["tokens_out"], "cr12": b["cache_read"],
            "in12c": sum(c["tokens_in"] for c in core), "out12c": sum(c["tokens_out"] for c in core),
            "cr12c": sum(c["cache_read"] for c in core),
            "prof_in": sum(c["tokens_in"] for c in prof), "prof_out": sum(c["tokens_out"] for c in prof),
            "lat10": a["latency_s"], "lat12": b["latency_s"], "lat12c": b["latency_s"] - prof_dt,
            "cost10": a["cost_usd"], "cost12": b["cost_usd"],
            "tools10": [c["name"] for c in a["tool_calls"]], "tools12": [c["name"] for c in b["tool_calls"]],
            "same_answer": a["answer"] == b["answer"],
            "cls12": cls12, "cls10": (a["tokens"]["input"] - base["tokens"]["input"]) if base else None,
            "ans12": ans12[0] if ans12 else None, "ans10": base["tokens"]["input"] if base else None,
            "events": [e["event"] for e in b["events"]], "nodes12": b["nodes"], "node_stats": b["node_stats"],
            "has_failed_node_field": "failed_node" in b,
        })

    def tot(k):
        return sum(r[k] for r in rows)

    # --- cross-checks against figures already published from these files -----------------------------------------
    assert (tot("in10"), tot("out10")) == (64308, 3436), "Stage 10 note: hybrid 64 308 / 3 436"
    assert (tot("in12"), tot("out12"), tot("cr12")) == (92592, 4496, 29440), "Stage 12 summary.txt"
    lat10, lat12, lat12c = [r["lat10"] for r in rows], [r["lat12"] for r in rows], [r["lat12c"] for r in rows]
    assert (round(pct(lat12, 50), 2), round(pct(lat12, 95), 2)) == (4.43, 8.63), "Stage 12 summary.txt p50/p95"
    assert round(sum(usd(r["in12"], r["out12"], r["cr12"], cached_price=True) for r in rows), 4) == 0.0354
    assert round(tot("cost12"), 4) == 0.0442

    agree_arch = [r for r in rows if r["arch10"] == r["arch12"]]
    agree_lvl = [r for r in rows if r["lvl10"] == r["lvl12"]]
    agree_int = [r for r in rows if r["int10"] == r["int12"]]
    differ = [r for r in rows if r["arch10"] != r["arch12"]]
    tool_rows = [r for r in rows if r["tools10"] or r["tools12"]]
    same_tools = [r for r in tool_rows if r["tools10"] == r["tools12"]]
    diff_tools = [r for r in tool_rows if r["tools10"] != r["tools12"]]
    same_answer = [r for r in rows if r["same_answer"]]
    routes = ("direct_answer", "workflow", "agent")
    dist10 = " / ".join(str(sum(r["arch10"] == k for r in rows)) for k in routes)
    dist12 = " / ".join(str(sum(r["arch12"] == k for r in rows)) for k in routes)

    # token deltas that can be attributed to the prompt text (same request, same branch)
    cls_rows = [r for r in rows if r["cls10"] is not None]
    cls_delta = sorted({r["cls12"] - r["cls10"] for r in cls_rows})
    ans_rows = [r for r in rows if r["ans10"] is not None and r["arch10"] == r["arch12"]]
    ans_delta = sorted({r["ans12"] - r["ans10"] for r in ans_rows})
    agent_rows = [r for r in rows if r["arch10"] == "agent" and r["arch12"] == "agent"]
    cls_mean12 = tot("cls12") / 30
    ans12_direct = [r["ans12"] for r in rows if r["arch12"] == "direct_answer"]
    direct10_same = [single["direct"][r["id"]]["tokens"]["input"] for r in rows if r["arch12"] == "direct_answer"]

    # node-level view (Stage 12 only)
    node_time, node_in = {}, {}
    for r in rows:
        for nd, st in r["node_stats"].items():
            node_time[nd] = node_time.get(nd, 0.0) + st["time_s"]
            node_in[nd] = node_in.get(nd, 0) + st["tokens_in"]
    wall12 = sum(lat12)
    overhead_t = node_time["classify_complexity"] + node_time["remember"]
    rem_in = node_in["remember"]
    events = [e for r in rows for e in r["events"]]

    def cost_cached(prefix):
        if prefix == "10":
            return sum(usd(r["in10"], r["out10"], r["cr10"], cached_price=True) for r in rows)
        if prefix == "12":
            return sum(usd(r["in12"], r["out12"], r["cr12"], cached_price=True) for r in rows)
        return sum(usd(r["in12c"], r["out12c"], r["cr12c"], cached_price=True) for r in rows)

    cost10_rec, cost12_rec = tot("cost10"), tot("cost12")
    cost12c_list = sum(usd(r["in12c"], r["out12c"]) for r in rows)
    c10, c12, c12c = cost_cached("10"), cost_cached("12"), cost_cached("12c")

    L = []
    w = L.append
    w("# Stage 10 hybrid run vs Stage 12 traced run on the same 30 requests")
    w("")
    w("Generated by `scripts/stage12_compare.py` from recorded files only (no model call, no re-run): "
      "`eval/results/stage10/hybrid.jsonl` (the headline Stage 10 hybrid run, complexity guide v4) and the "
      f"records labelled `{LABEL}` in `eval/results/stage12/traces.jsonl`; `eval/results/stage10/direct.jsonl` and "
      "`workflow.jsonl` are used only to derive the classifier's input in Stage 10. Both sets of results are historical "
      "(2026-12-14); this file only puts them side by side.")
    w("")
    w("## Configuration: what differs between the two runs")
    w("")
    w("This is not a controlled comparison. The request file and the model are the same; the following are not.")
    w("")
    w("| | Stage 10 hybrid run | Stage 12 traced run |")
    w("|---|---|---|")
    w(f"| started (UTC) | {m10['started'][:16].replace('T', ' ')} | {m12['started'][:16].replace('T', ' ')} |")
    w("| code | `6e0a27a` (Stage 10 code, guide v4) | `ac71386` (adds the Stage 11 approval node and prompt text, the Stage 12 tracing) |")
    w("| graph | `build_version(\"hybrid\")`: classifier and the three branches, no memory nodes | `build_graph()`, as `run.py` deploys it: "
      "`load_profile` and `remember` around the same router, and the approval step inside the agent loop (not reached in this run) |")
    w("| prompts | Stage 10 text | longer: the intent and complexity guides gained the `action` clauses, the direct and grounded "
      "answers a no-tools note, the agent prompt the write-tool rules, and the agent is given four more tool schemas (`list_library` and the three write tools) |")
    w(f"| data flags | `ARXIV_LIVE={m10['env']['ARXIV_LIVE']}`, `S2_LIVE={m10['env']['S2_LIVE']}` (offline) | flags unset, so the "
      "code defaults apply: arXiv offline, Semantic Scholar live with the disk cache |")
    w("| token count | `UsageMetadataCallbackHandler` over every chat-model call of the run, plus tiktoken embedding tokens for "
      "`retrieve` | a callback that records every chat-model call with its node; no embedding tokens |")
    w("| cost as recorded | every input token at list price, plus embedding tokens | every input token at list price (the record "
      "predates the review that applied the cached price) |")
    w("| latency | wall time around `graph.stream` | wall time of `run_traced`, including the two profile nodes |")
    w("")
    w("Both runs used `gpt-4.1-mini` at temperature 0 and one run per request, so the remaining differences between rows "
      "also include the model's run-to-run variation.")
    w("")
    w("## Aggregate (30 requests)")
    w("")
    w("\"Stage 12 without profile nodes\" removes the `remember` model call and the time of `load_profile` and `remember` "
      "from each Stage 12 record (node time is the gap since the previous node finished), which approximates the scope the "
      "Stage 10 harness measured (its graph had no such nodes). It does not remove the effect of the longer prompts.")
    w("")
    w("| measure | Stage 10 hybrid | Stage 12 traced (whole run) | Stage 12 without profile nodes |")
    w("|---|---|---|---|")
    w("| runs completed / errors / budget stops | 30 / 0 / 0 | 30 / 0 / 0 | same |")
    w(f"| route direct / workflow / agent | {dist10} | {dist12} | same |")
    w(f"| route agreement with Stage 10 | | {len(agree_arch)}/30 branches, {len(agree_lvl)}/30 levels, {len(agree_int)}/30 intents | same |")
    w(f"| model calls (total) | {tot('calls10')} | {tot('calls12')} | {tot('calls12c')} |")
    w(f"| input tokens per request, mean (total) | {tot('in10') / 30:.0f} ({n(tot('in10'))}) | {tot('in12') / 30:.0f} ({n(tot('in12'))}) "
      f"| {tot('in12c') / 30:.0f} ({n(tot('in12c'))}) |")
    w(f"| of which served from the prompt cache (total) | {n(tot('cr10'))} | {n(tot('cr12'))} | {n(tot('cr12c'))} |")
    w(f"| output tokens per request, mean (total) | {tot('out10') / 30:.0f} ({n(tot('out10'))}) | {tot('out12') / 30:.0f} ({n(tot('out12'))}) "
      f"| {tot('out12c') / 30:.0f} ({n(tot('out12c'))}) |")
    w(f"| latency p50 / p95 (nearest rank) | {pct(lat10, 50):.2f} s / {pct(lat10, 95):.2f} s | {pct(lat12, 50):.2f} s / {pct(lat12, 95):.2f} s "
      f"| {pct(lat12c, 50):.2f} s / {pct(lat12c, 95):.2f} s |")
    w(f"| cost as recorded, total (mean) | ${cost10_rec:.4f} (${cost10_rec / 30:.5f}) | ${cost12_rec:.4f} (${cost12_rec / 30:.5f}) "
      f"| ${cost12c_list:.4f} (${cost12c_list / 30:.5f}), recomputed at the same convention |")
    w(f"| cost recomputed, cached input at the cached price, no embeddings | ${c10:.4f} | ${c12:.4f} | ${c12c:.4f} |")
    w(f"| tool calls (total) | {sum(len(r['tools10']) for r in rows)} | {sum(len(r['tools12']) for r in rows)} | same |")
    w(f"| answers byte-identical to Stage 10 | | {len(same_answer)}/30 ({', '.join(r['id'] for r in same_answer)}) | |")
    w("")
    w("Where the runs differ, request by request:")
    w("")
    for r in differ:
        w(f"- **{r['id']}** ({r['cls']}): Stage 10 routed it {r['lvl10']} → `{r['arch10']}`, Stage 12 {r['lvl12']} → `{r['arch12']}`; "
          f"the other {len(agree_arch)} requests took the same branch at the same level.")
    for r in diff_tools:
        w(f"- **{r['id']}**: tools `{', '.join(r['tools10'])}` in Stage 10, `{', '.join(r['tools12'])}` in Stage 12; "
          f"model calls {r['calls10']} → {r['calls12']}.")
    w(f"- Tool sequences are otherwise identical: {len(same_tools)} of the {len(tool_rows)} requests that called tools.")
    w("")
    w("## Where the token difference comes from")
    w("")
    d_in = tot("in12") - tot("in10")
    w(f"Stage 12 read {n(d_in)} more input tokens than Stage 10 over the 30 requests. Of these, {n(rem_in)} are the `remember` "
      f"calls, which the Stage 10 graph did not have. The rest is mostly longer prompt text:")
    w("")
    w(f"- On the {len(cls_rows)} requests that Stage 10 sent to the direct or workflow branch, its classifier's input can be "
      "derived exactly (hybrid row minus the single system's row on the same branch, both single calls with a fixed prompt; "
      "the single systems ran in the first Stage 10 run at `5dbfc29`, whose code differs from `6e0a27a` only in the "
      "complexity guide, so their answer prompts are the same). "
      f"Stage 12's classifier read {', '.join(f'+{x}' for x in cls_delta)} tokens on every one of them: the guide text grew; "
      "the requests did not.")
    w(f"- On the {len(ans_rows)} requests answered by the same direct or workflow branch in both runs, the answer node read "
      f"{', '.join(f'+{x}' for x in ans_delta)} tokens on every one (the no-tools note added in Stage 11). On the {len(ans12_direct)} requests Stage 12 answered directly, its "
      f"direct answer node averaged {statistics.mean(ans12_direct):.0f} input tokens; the Stage 10 direct system averaged "
      f"{statistics.mean(direct10_same):.0f} on the same requests.")
    agent_d = sum(r["in12c"] - r["in10"] for r in agent_rows)
    assert len(cls_delta) == 1
    # agent requests with the same tools and the same number of calls: delta - classifier growth, per agent call
    like = [r for r in agent_rows if r["tools10"] == r["tools12"] and r["calls12c"] == r["calls10"]]
    per_call = {r["id"]: (r["in12c"] - r["in10"] - cls_delta[0]) / (r["calls10"] - 1) for r in like}
    common = statistics.mode(per_call.values())
    exact = [r for r in like if per_call[r["id"]] == common]
    off = [r for r in like if per_call[r["id"]] != common]
    off_txt = "; ".join(f"{r['id']} is {abs(r['in12c'] - r['in10'] - cls_delta[0] - common * (r['calls10'] - 1)):.0f} tokens off"
                        for r in off)
    w(f"- On the {len(agent_rows)} agent requests the difference without `remember` is {n(agent_d)} tokens. Stage 10 recorded no "
      f"per-call tokens, but on {len(exact)} of the {len(like)} agent requests with the same tools and the same number of calls "
      f"the difference is exactly +{cls_delta[0]} plus +{common:.0f} for every agent call"
      f"{' (' + off_txt + ')' if off else ''}. This fits the longer classifier guide plus the longer agent prompt and the "
      "four added tool schemas sent on every agent call; it is inferred from the totals, not measured per call. The other "
      f"agent requests ({', '.join(r['id'] for r in agent_rows if r not in like)}) changed their tools, as listed above.")
    w("")
    w("## What the Stage 12 record shows that the Stage 10 record could not")
    w("")
    w("| | Stage 10 record | Stage 12 record (this run) |")
    w("|---|---|---|")
    w("| node timing | node names in order, no times | wall time per node: for example "
      f"`classify_complexity` {node_time['classify_complexity']:.2f} s and `remember` {node_time['remember']:.2f} s, "
      f"together {overhead_t / wall12:.0%} of the {wall12:.1f} s total |")
    w(f"| tokens per call | one total per request and a call count | every model call with its node: the classifier "
      f"averaged {cls_mean12:.0f} input tokens a request ({tot('cls12') / tot('in12'):.0%} of all input), `remember` "
      f"{rem_in / 30:.0f} input tokens a request |")
    w(f"| custom events | none (retrieved ids are a field) | {len(events)} events, all `retrieval` from the workflow's `retrieve` node; "
      "no `retry`, `budget_exhausted`, `classifier_fallback` or `memory_not_updated` fired |")
    w("| tool runs | name, status and the first 500 characters of the result | name, node, status, latency and error of each run |")
    no_field = sum(not r["has_failed_node_field"] for r in rows)
    w(f"| failed node | the exception text only | read from the checkpoint since the Stage 12 review; these {no_field} records "
      "predate that field, and neither run had a failure (the two induced failures are in `summary_failures.txt`) |")
    w("")
    w("## Per request")
    w("")
    w("Tokens are input / output as each harness counted them (Stage 12 including `remember`); cost as recorded.")
    w("")
    w("| id | class | branch S10 → S12 | calls S10 / S12 | tokens S10 | tokens S12 | latency S10 / S12 s | cost S10 / S12 $ | same tools | same answer |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    short = {"direct_answer": "direct", "workflow": "workflow", "agent": "agent"}
    for r in rows:
        br = short[r["arch10"]] if r["arch10"] == r["arch12"] else f"{short[r['arch10']]} → {short[r['arch12']]}"
        tools = "—" if not (r["tools10"] or r["tools12"]) else ("yes" if r["tools10"] == r["tools12"] else "no")
        w(f"| {r['id']} | {r['cls']} | {br} | {r['calls10']} / {r['calls12']} | {n(r['in10'])} / {r['out10']} | {n(r['in12'])} / {r['out12']} "
          f"| {r['lat10']:.2f} / {r['lat12']:.2f} | {r['cost10']:.6f} / {r['cost12']:.6f} | {tools} | {'yes' if r['same_answer'] else 'no'} |")
    w("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the file on disk instead of writing it")
    args = ap.parse_args(argv)
    text = build()
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print(f"{OUT.relative_to(ROOT).as_posix()}: {'matches the records' if same else 'DIFFERS from the records'}")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
