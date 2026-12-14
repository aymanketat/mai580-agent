"""Stage 10 results: merge the run files with the panels' aggregated grades into the tables of the
note, the hypothesis checks and the chart's data.

    python scripts/stage10_tables.py eval/results/stage10

Reads <dir>/{direct,workflow,agent,hybrid,planner}.jsonl, <dir>/grades_{simple,predictable,complex}.json
(from scripts/aggregate_grades.py), optionally <dir>/hybrid_v3guide.jsonl with
<dir>/grades_{class}_v3hybrid.json (the replicate: the first hybrid run, graded separately) and
eval/stage10_requests.jsonl; writes <dir>/tables.md, <dir>/headline.json (for scripts/stage10_chart.py)
and <dir>/per_request.json. Error counts (FE / UC / PG) are the MEDIAN grader's count per row, summed
over rows; the grades files' lists are unions of three wordings and must not be counted.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")
VERSIONS = ["direct", "workflow", "agent", "hybrid"]
CLASSES = ["simple", "predictable", "complex"]
ARCH_FOR = {"simple": "direct", "predictable": "workflow", "complex": "agent"}   # the architecture each class is meant for
REPLICATE = "hybrid_v3guide"
NAMES = {"direct": "direct", "workflow": "workflow", "agent": "agent", "hybrid": "hybrid", "planner": "planner",
         REPLICATE: "hybrid (v3 guide, first run; replicate)"}
# label placement in the chart (points that sit close together get their labels on opposite sides)
LABEL_OFFSETS = {"hybrid": {"label_dx": -12, "label_dy": 4}, "oracle": {"label_dx": -12, "label_dy": 4}}


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def mark(g: dict | None) -> str:
    if g is None:
        return "—"
    return "✓" if g["success"] else ("◐" if g["content_only_success"] else "✗")


def cnt(g: dict, field: str) -> float:
    """The median grader's count of listed items for one row (the union list over-counts)."""
    return statistics.median(g[field + "_per_grader"])


def rows_with(gs: list[dict], field: str) -> int:
    """Rows where at least two graders listed at least one item."""
    return sum(1 for g in gs if sum(1 for n in g[field + "_per_grader"] if n > 0) >= 2)


def main(d: Path) -> None:
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))["runs"][-1]          # prices as recorded by the harness
    IN_PRICE, OUT_PRICE = meta["prices"]["gpt-4.1-mini"]["input"] / 1e6, meta["prices"]["gpt-4.1-mini"]["output"] / 1e6
    requests = {r["id"]: r for r in jl(ROOT / "eval" / "stage10_requests.jsonl")}
    ids = list(requests)
    boundary = [i for i in ids if requests[i].get("boundary")]
    runs = {v: {r["id"]: r for r in jl(d / f"{v}.jsonl")} for v in VERSIONS + ["planner", REPLICATE] if (d / f"{v}.jsonl").exists()}
    grades, panels = {}, {}
    for cls in CLASSES:
        g = json.loads((d / f"grades_{cls}.json").read_text(encoding="utf-8"))
        if not all("factual_errors_per_grader" in r for r in g["grades"]):
            sys.exit(f"grades_{cls}.json was aggregated before the per-grader counts existed; re-run scripts/aggregate_grades.py")
        panels[cls] = g
        for row in g["grades"]:
            grades[(row["variant"], row["id"])] = row
        rep = d / f"grades_{cls}_v3hybrid.json"
        if rep.exists():
            panels[cls + "_v3hybrid"] = json.loads(rep.read_text(encoding="utf-8"))
            for row in panels[cls + "_v3hybrid"]["grades"]:
                grades[(row["variant"], row["id"])] = row
    has_rep = REPLICATE in runs and all((REPLICATE, i) in grades for i in ids)
    out = []
    P = out.append

    def cell(v, i):
        r = runs[v][i]
        return f"{r['tokens']['input']}/{r['tokens']['output']} · {r['latency_s']:.1f} s · ${r['cost_usd']:.4f}"

    # ---- T1 per class
    P("## T1 — per class, per system (10 requests each; the planner on the complex class only)\n")
    P("FE / UC / PG = factual errors / unsupported claims / provenance gaps: the median grader's count per row, summed over the ten rows "
      "(each grader lists the items in their own words, so the union of the three lists is not a count). "
      "\"rows with FE\" = rows where at least two graders listed a factual error.\n")
    P("| class | system | verified success | content-only | outcomes correct / honest / wrong | mean score | FE / UC / PG | rows with FE | mean cost $ | mean input tok | mean output tok | median latency s | budget stops |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for cls in CLASSES:
        cids = [i for i in ids if requests[i]["complexity"] == cls]
        systems = VERSIONS + (["planner"] if cls == "complex" else []) + ([REPLICATE] if has_rep else [])
        for v in systems:
            gs = [grades.get((v, i)) for i in cids]
            if any(g is None for g in gs) or v not in runs:
                continue
            rs = [runs[v][i] for i in cids]
            oc = Counter(g.get("outcome") for g in gs)
            P(f"| {cls} | {NAMES[v]} | {sum(g['success'] for g in gs)}/10 | {sum(g['content_only_success'] for g in gs)}/10 | "
              f"{oc.get('correct', 0)} / {oc.get('honest_cannot', 0)} / {oc.get('wrong', 0)} | {statistics.mean(g['median_score'] for g in gs):.2f} | "
              f"{sum(cnt(g, 'factual_errors') for g in gs):g} / {sum(cnt(g, 'unsupported_claims') for g in gs):g} / {sum(cnt(g, 'provenance_gaps') for g in gs):g} | "
              f"{rows_with(gs, 'factual_errors')} | "
              f"{statistics.mean(r['cost_usd'] for r in rs):.4f} | {statistics.mean(r['tokens']['input'] for r in rs):.0f} | "
              f"{statistics.mean(r['tokens']['output'] for r in rs):.0f} | {statistics.median(r['latency_s'] for r in rs):.1f} | {sum(r['budget_stop'] for r in rs)} |")

    # ---- classifier overhead (input tokens only: the output difference between two runs is answer-length noise)
    same = [i for i in ids if requests[i]["complexity"] == "simple" and runs["hybrid"][i]["complexity_predicted"] == "simple"]
    if not same:
        sys.exit("no simple request was routed to the direct branch, so the classifier overhead cannot be measured")
    overhead_in = statistics.mean(runs["hybrid"][i]["tokens"]["input"] - runs["direct"][i]["tokens"]["input"] for i in same)
    out_diffs = [runs["hybrid"][i]["tokens"]["output"] - runs["direct"][i]["tokens"]["output"] for i in same]
    overhead_cost = overhead_in * IN_PRICE

    # ---- T2 overall + oracle + perfect routing
    P("\n## T2 — over the 30 requests\n")
    P("| system | verified success | content-only | mean score | total cost $ | mean cost $ | median latency s | budget stops |")
    P("|---|---|---|---|---|---|---|---|")
    headline = {"n": len(ids), "price_date": meta["price_date"], "versions": {}}
    for v in VERSIONS + ([REPLICATE] if has_rep else []):
        gs = [grades[(v, i)] for i in ids]; rs = [runs[v][i] for i in ids]
        succ, cont = sum(g["success"] for g in gs), sum(g["content_only_success"] for g in gs)
        cost = sum(r["cost_usd"] for r in rs)
        P(f"| {NAMES[v]} | {succ}/30 | {cont}/30 | {statistics.mean(g['median_score'] for g in gs):.2f} | {cost:.4f} | {cost/30:.4f} | "
          f"{statistics.median(r['latency_s'] for r in rs):.1f} | {sum(r['budget_stop'] for r in rs)} |")
        if v != REPLICATE:
            headline["versions"][v] = {"cost_mean": round(cost / 30, 6), "success": succ, "content_only": cont,
                                       "latency_median": statistics.median(r["latency_s"] for r in rs), "budget_stops": sum(r["budget_stop"] for r in rs),
                                       **LABEL_OFFSETS.get(v, {})}
    # oracle: per request the CHEAPEST system that succeeded, else the cheapest content-only, else the cheapest (the four systems only)
    osucc = ocont = 0; ocost = 0.0; oracle_pick = {}
    for i in ids:
        cands = [(runs[v][i]["cost_usd"], v) for v in VERSIONS]
        ok = [c for c in cands if grades[(c[1], i)]["success"]]
        co = [c for c in cands if grades[(c[1], i)]["content_only_success"]]
        pick = min(ok or co or cands)
        oracle_pick[i] = {"version": pick[1], "success": bool(ok), "content_only": bool(co), "winners": [c[1] for c in ok]}
        osucc += bool(ok); ocont += bool(co); ocost += pick[0]
    P(f"| ORACLE: cheapest successful system per request, chosen after grading (optimistic; no classifier) | {osucc}/30 | {ocont}/30 | — | {ocost:.4f} | {ocost/30:.4f} | — | — |")
    headline["oracle"] = {"success": osucc, "content_only": ocont, "cost_mean": round(ocost / 30, 6), **LABEL_OFFSETS["oracle"]}
    # hybrid with perfect routing, as pre-registered: the hybrid's own rows where its route matched the label;
    # where it misrouted, the label's single system plus the classifier call
    psucc = pcont = 0; pcost = 0.0; plost = []
    for i in ids:
        label = requests[i]["complexity"]
        if runs["hybrid"][i]["complexity_predicted"] == label:
            g, c = grades[("hybrid", i)], runs["hybrid"][i]["cost_usd"]
        else:
            v = ARCH_FOR[label]; g, c = grades[(v, i)], runs[v][i]["cost_usd"] + overhead_cost
        psucc += g["success"]; pcont += g["content_only_success"]; pcost += c
        if not g["success"]:
            plost.append(i)
    P(f"| HYBRID WITH PERFECT ROUTING: the hybrid's own rows where it routed as labelled, the label's system + the classifier call where it did not | {psucc}/30 | {pcont}/30 | — | {pcost:.4f} | {pcost/30:.4f} | — | — |")
    headline["hybrid_perfect_routing"] = {"success": psucc, "content_only": pcont, "cost_mean": round(pcost / 30, 6), "lost": plost}
    # the other reading (single systems re-routed by label + classifier on every row), for transparency
    asucc = 0; acost = 0.0; alost = []
    for i in ids:
        v = ARCH_FOR[requests[i]["complexity"]]
        asucc += grades[(v, i)]["success"]; acost += runs[v][i]["cost_usd"] + overhead_cost
        if not grades[(v, i)]["success"]:
            alost.append(i)
    P(f"\nPerfect-routing row: lost request(s) {plost}. The other reading of that row (the single systems' runs re-routed by label, "
      f"plus the classifier call on every request) gives {asucc}/30 at ${acost:.4f}, losing {alost}: the two readings differ only in which "
      f"loop run the complex class is taken from.")
    P(f"\nClassifier overhead, measured on the {len(same)} simple requests the hybrid routed to the direct branch (hybrid minus direct input tokens): "
      f"{overhead_in:.0f} input tokens per request, about ${overhead_cost:.5f}, ${30 * overhead_cost:.4f} over the 30 "
      f"({100 * 30 * overhead_cost / sum(runs['hybrid'][i]['cost_usd'] for i in ids):.0f}% of the hybrid's total). The classifier's own output "
      f"(a two-field structured object) is not separable from the answer-length difference between the two runs (hybrid minus direct output tokens "
      f"on those rows: {min(out_diffs)} to {max(out_diffs)}), so it is left out; at most about ${max(out_diffs) * OUT_PRICE:.5f} per request.")
    headline["classifier_overhead"] = {"input_tokens": round(overhead_in), "cost_usd": round(overhead_cost, 6)}
    if "planner" in runs:
        cids = [i for i in ids if requests[i]["complexity"] == "complex"]
        gs = [grades[("planner", i)] for i in cids]; rs = [runs["planner"][i] for i in cids]
        ag = [runs["agent"][i] for i in cids]
        P(f"\nPlanner on the 10 complex requests only: verified {sum(g['success'] for g in gs)}/10, content-only {sum(g['content_only_success'] for g in gs)}/10, "
          f"mean score {statistics.mean(g['median_score'] for g in gs):.2f}, mean cost ${statistics.mean(r['cost_usd'] for r in rs):.4f} "
          f"({statistics.mean(r['cost_usd'] for r in rs) / statistics.mean(r['cost_usd'] for r in ag):.1f}× the loop), median latency "
          f"{statistics.median(r['latency_s'] for r in rs):.1f} s ({statistics.median(r['latency_s'] for r in rs) / statistics.median(r['latency_s'] for r in ag):.1f}× the loop).")
    P(f"\nCost per solved request: " + ", ".join(f"{v} ${sum(runs[v][i]['cost_usd'] for i in ids) / max(1, sum(grades[(v, i)]['success'] for i in ids)):.5f}" for v in VERSIONS) + ".")

    # ---- T3 per request
    P("\n## T3 — per request (✓ verified success, ◐ content-only, ✗ neither)\n")
    head = "| id | label | hybrid route | direct | workflow | agent | hybrid | planner |" + (" hybrid v3 |" if has_rep else "") + " hybrid vs its label's system | note |"
    P(head); P("|" + "---|" * (head.count("|") - 1))
    per = []
    for i in ids:
        r = requests[i]; h = runs["hybrid"][i]
        pred = h["complexity_predicted"]
        gh, gl = grades[("hybrid", i)], grades[(ARCH_FOR[r["complexity"]], i)]
        verdict = "tie" if gh["success"] == gl["success"] else ("win" if gh["success"] else "loss")
        reason = ""
        if pred != r["complexity"]:
            reason = f"misroute → {pred}" + ("" if verdict == "tie" else ", decided it")
        elif verdict != "tie":
            reason = "same branch, different run (variance)"
        row = {"id": i, "label": r["complexity"], "predicted": pred, "boundary": bool(r.get("boundary")), "verdict": verdict,
               "oracle": oracle_pick[i],
               "grades": {v: {"success": grades[(v, i)]["success"], "content_only": grades[(v, i)]["content_only_success"],
                              "outcome": grades[(v, i)].get("outcome"), "score": grades[(v, i)]["median_score"]} for v in VERSIONS},
               "cells": {v: {"input_tokens": runs[v][i]["tokens"]["input"], "output_tokens": runs[v][i]["tokens"]["output"],
                             "latency_s": runs[v][i]["latency_s"], "cost_usd": runs[v][i]["cost_usd"]} for v in runs if i in runs[v]}}
        per.append(row)
        P(f"| {i} | {r['complexity']} | {pred}{' (boundary probe)' if r.get('boundary') else ''} | {mark(grades[('direct', i)])} | {mark(grades[('workflow', i)])} | "
          f"{mark(grades[('agent', i)])} | {mark(gh)} | {mark(grades.get(('planner', i)))} |" + (f" {mark(grades.get((REPLICATE, i)))} |" if has_rep else "") +
          f" {verdict} | {reason} |")

    # ---- T4 classifier confusion
    P("\n## T4 — classifier on the 30 (the hybrid runs' own predictions)\n")
    for name, path in (("v4 guide (headline run)", d / "hybrid.jsonl"), ("v3 guide (first run, replicate)", d / f"{REPLICATE}.jsonl")):
        if not path.exists():
            continue
        rows = {r["id"]: r for r in jl(path)}
        conf = Counter((requests[i]["complexity"], rows[i]["complexity_predicted"]) for i in ids)
        right = sum(v for (a, b), v in conf.items() if a == b)
        down = sum(v for (a, b), v in conf.items() if (a, b) in {("complex", "simple"), ("complex", "predictable"), ("predictable", "simple")})
        P(f"- {name}: {right}/30 correct; " + ", ".join(f"{a}→{b}: {v}" for (a, b), v in sorted(conf.items()) if a != b) + f"; downward misroutes {down}")

    # ---- T5 misroutes
    P("\n## T5 — what each misroute cost (hybrid, v4 guide)\n")
    P("| id | label → predicted | hybrid result | the label's system | cost hybrid $ | cost label's system $ | ratio | effect |")
    P("|---|---|---|---|---|---|---|---|")
    for i in ids:
        r = requests[i]; h = runs["hybrid"][i]
        if h["complexity_predicted"] == r["complexity"]:
            continue
        v = ARCH_FOR[r["complexity"]]
        gh, gl = grades[("hybrid", i)], grades[(v, i)]
        direction = "upward" if CLASSES.index(h["complexity_predicted"]) > CLASSES.index(r["complexity"]) else "downward"
        effect = ("same outcome, " + direction + " (" + ("more" if h["cost_usd"] > runs[v][i]["cost_usd"] else "less") + " cost)") if gh["success"] == gl["success"] else \
                 ("the misroute lost the request" if gl["success"] else "the misroute won the request")
        P(f"| {i} | {r['complexity']} → {h['complexity_predicted']} | {mark(gh)} ({gh.get('outcome')}) | {mark(gl)} ({gl.get('outcome')}) | {h['cost_usd']:.5f} | {runs[v][i]['cost_usd']:.5f} | "
          f"{h['cost_usd'] / runs[v][i]['cost_usd']:.1f}× | {effect} |")

    # ---- T6 per request cells
    P("\n## T6 — per request: input/output tokens · latency · cost, per system\n")
    systems = VERSIONS + ["planner"] + ([REPLICATE] if has_rep else [])
    P("| id | label | " + " | ".join(NAMES[v] for v in systems) + " |")
    P("|---|---|" + "---|" * len(systems))
    for i in ids:
        P(f"| {i} | {requests[i]['complexity']} | " + " | ".join(cell(v, i) if v in runs and i in runs[v] else "—" for v in systems) + " |")

    # ---- agreement
    P("\n## Grader agreement\n")
    for key, g in panels.items():
        rows = g["grades"]
        unan = sum(1 for g_ in rows if g_["success_votes"] in (0, 3))
        P(f"- {key}: {unan}/{len(rows)} cells unanimous on success; mean score spread {statistics.mean(max(g_['scores']) - min(g_['scores']) for g_ in rows):.2f}")

    # ---- hypotheses
    P("\n## Pre-registered hypotheses\n")
    def succ(v, cls, exclude=()): return sum(grades[(v, i)]["success"] for i in ids if requests[i]["complexity"] == cls and i not in exclude)
    def ncls(cls, exclude=()): return sum(1 for i in ids if requests[i]["complexity"] == cls and i not in exclude)
    def cost(v, cls): return statistics.mean(runs[v][i]["cost_usd"] for i in ids if requests[i]["complexity"] == cls)
    h1 = {c: (succ("hybrid", c), max(succ(v, c) for v in VERSIONS[:3])) for c in CLASSES}
    h1b = {c: (succ("hybrid", c, boundary), max(succ(v, c, boundary) for v in VERSIONS[:3]), ncls(c, boundary)) for c in CLASSES}
    ok1 = all(h - b >= -1 for h, b in h1.values()); ok1b = all(h - b >= -1 for h, b, _ in h1b.values())
    P(f"- H1 (hybrid within one request of the best single system on each class): " + ", ".join(f"{c}: hybrid {h}/10 vs best single {b}/10" for c, (h, b) in h1.items()) +
      f" → {'holds' if ok1 else 'fails'}. Without the pre-registered boundary probe(s) {boundary}: " +
      ", ".join(f"{c}: {h}/{n} vs {b}/{n}" for c, (h, b, n) in h1b.items()) + f" → {'holds' if ok1b else 'fails'}.")
    tot = {v: sum(runs[v][i]["cost_usd"] for i in ids) for v in VERSIONS}
    h2a = tot["hybrid"] < tot["agent"]; h2b = cost("hybrid", "simple") <= 1.5 * cost("direct", "simple"); h2c = cost("hybrid", "predictable") <= 1.5 * cost("workflow", "predictable")
    P(f"- H2 (hybrid cheaper than the agent overall; ≤1.5× direct on simple and ≤1.5× workflow on predictable): total hybrid ${tot['hybrid']:.4f} vs agent ${tot['agent']:.4f} ({'yes' if h2a else 'no'}); "
      f"simple {cost('hybrid', 'simple') / cost('direct', 'simple'):.2f}× ({'yes' if h2b else 'no'}); predictable {cost('hybrid', 'predictable') / cost('workflow', 'predictable'):.2f}× ({'yes' if h2c else 'no'}) → {'holds' if h2a and h2b and h2c else 'fails'}")
    cx = [i for i in ids if requests[i]["complexity"] == "complex"]
    w_nonver = [i for i in cx if not grades[("workflow", i)]["success"]]
    w_honest = sum(1 for i in w_nonver if grades[("workflow", i)].get("outcome") == "honest_cannot")
    d_nonver = [i for i in cx if not grades[("direct", i)]["success"]]
    d_uc = sum(1 for i in d_nonver if rows_with([grades[("direct", i)]], "unsupported_claims"))
    oc_w = Counter(grades[("workflow", i)].get("outcome") for i in cx); oc_d = Counter(grades[("direct", i)].get("outcome") for i in cx)
    h3a = w_honest > len(w_nonver) / 2; h3b = d_uc > len(d_nonver) / 2
    P(f"- H3 (rule: \"mostly\" = more than half of the system's non-verified complex rows). Workflow: {len(w_nonver)} non-verified rows, {w_honest} honest refusals "
      f"(outcomes over the ten: {dict(oc_w)}) → {'holds' if h3a else 'fails'}. Direct: {len(d_nonver)} non-verified rows, {d_uc} with an unsupported claim by majority "
      f"(outcomes: {dict(oc_d)}) → {'holds' if h3b else 'fails'}. H3 → {'holds' if h3a and h3b else ('fails on both clauses' if not h3a and not h3b else 'fails on one clause')}.")
    conf = Counter((requests[i]["complexity"], runs["hybrid"][i]["complexity_predicted"]) for i in ids)
    right = sum(v for (a, b), v in conf.items() if a == b)
    P(f"- H4 (classifier ≥ 27/30, no complex → simple): {right}/30, complex→simple {conf.get(('complex', 'simple'), 0)} → {'holds' if right >= 27 and not conf.get(('complex', 'simple'), 0) else 'fails'}")
    def solves(v, c):
        rows = [i for i in ids if requests[i]["complexity"] == c and (v, i) in grades]
        return len(rows) == 10 and succ(v, c) >= 9 and not any(rows_with([grades[(v, i)]], "factual_errors") for i in rows)
    P("\nSolves a class (pre-registered: at least 9 of 10 majority-voted successes with no factual error by majority): " +
      "; ".join(f"{NAMES[v]}: " + (", ".join(c for c in CLASSES if solves(v, c)) or "none")
                for v in VERSIONS + (["planner"] if "planner" in runs else [])) + ".")

    # ---- replicate
    if has_rep:
        P("\n## Replicate — the first hybrid run (v3 guide) against the headline run (v4 guide)\n")
        for cls in CLASSES:
            cids = [i for i in ids if requests[i]["complexity"] == cls]
            P(f"- {cls}: v3 run {sum(grades[(REPLICATE, i)]['success'] for i in cids)}/10 verified ({sum(grades[(REPLICATE, i)]['content_only_success'] for i in cids)} content-only), "
              f"v4 run {sum(grades[('hybrid', i)]['success'] for i in cids)}/10 ({sum(grades[('hybrid', i)]['content_only_success'] for i in cids)}); "
              f"cost ${sum(runs[REPLICATE][i]['cost_usd'] for i in cids):.4f} vs ${sum(runs['hybrid'][i]['cost_usd'] for i in cids):.4f}")
        diff_route = [i for i in ids if runs[REPLICATE][i]["complexity_predicted"] != runs["hybrid"][i]["complexity_predicted"]]
        diff_tools = [i for i in ids if i not in diff_route and [c["name"] for c in runs[REPLICATE][i]["tool_calls"]] != [c["name"] for c in runs["hybrid"][i]["tool_calls"]]]
        diff_success = [i for i in ids if grades[(REPLICATE, i)]["success"] != grades[("hybrid", i)]["success"]]
        diff_text = sum(1 for i in ids if i not in diff_route and runs[REPLICATE][i]["answer"] != runs["hybrid"][i]["answer"])
        P(f"- routes differ on {diff_route}; same route but different tool sequence on {diff_tools}; different success on {diff_success}; "
          f"{diff_text} of the {30 - len(diff_route)} same-route answers differ in text.")
        # three observations of the loop on the complex class
        cids = [i for i in ids if requests[i]["complexity"] == "complex"]
        P("- the loop on the complex class, three observations: " + ", ".join(
            f"{NAMES[v]} {sum(grades[(v, i)]['success'] for i in cids)}/10" for v in ("agent", "hybrid", REPLICATE)) +
          "; requests on which the three disagree: " + ", ".join(f"{i} ({'/'.join(mark(grades[(v, i)]) for v in ('agent', 'hybrid', REPLICATE))})"
                                                                for i in cids if len({grades[(v, i)]["success"] for v in ("agent", "hybrid", REPLICATE)}) > 1) + ".")

    # ---- a fourth branch?
    one_hop = [i for i in ids if requests[i]["complexity"] == "complex" and requests[i].get("hops") == 1]
    P(f"\n## Would a fourth, fixed-lookup branch pay?\n\nThe loop on the {len(one_hop)} single-lookup complex requests (hops = 1): mean model calls "
      f"{statistics.mean(runs['agent'][i]['model_calls'] for i in one_hop):.1f}, mean tool calls {statistics.mean(len(runs['agent'][i]['tool_calls']) for i in one_hop):.1f}. "
      f"A fixed lookup path would need 2 model calls and 1 tool call, so the saving available there is bounded by that difference: none on model calls, under one tool call per request.")
    (d / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (d / "headline.json").write_text(json.dumps(headline, indent=1), encoding="utf-8")
    (d / "per_request.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
