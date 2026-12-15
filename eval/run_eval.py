"""Stage 13: the evaluation harness (the tutorial's eval/run_eval.py, grown to several versions and repeats).

    python eval/run_eval.py --versions stage-03 stage-05 stage-10 current --repeats 3 --out eval/results/stage13 \
        --worktrees <dir>

For every version and repeat it (1) runs the test set through that version with eval/version_driver.py in a
subprocess whose cwd and import path are the version's checkout (a git worktree of the tag under --worktrees,
created on demand; "current" is this repository), (2) judges every answer against the case's reference with an
LLM judge (structured output: correct, reason), (3) computes the tutorial's per-case metrics and writes
rows_<version>_rep<k>.jsonl and results_<version>.json (per-repeat summaries, mean and spread over the repeats);
meta_<version>.json records the commit, the environment flags, the prices, the workers and the other versions of
every run. `--rescore` re-scores recorded runs against a corrected test set without re-judging (each earlier scoring
is kept under scored_v1/, scored_v2/, ... and the rescore is recorded in meta). `--only` (a few cases) writes to
*_only files so a smoke run never overwrites a full run in the same folder.

Metrics per case (the tutorial's names):
  route_ok     the predicted intent equals the case's route (or one of its route_alt labels)
  tools_ok     the run finished (status ok) and the tool calls made cover the case's required set (or one of
               tools_alt) and contain nothing outside required + optional_tools; set logic on names, as in the tutorial
  extra_calls  max(0, calls made - the case's minimal number of calls): min_calls when the case declares one (a
               request that needs the same tool twice), else the size of the required set that tools_ok matched
  correct      the judge's verdict on the answer against the reference
  success      correct AND tools_ok: the judge sees only the answer text, so an answer that claims an action or a fact
               the tools never produced can be "correct"; success requires the right path as well
  latency, cost (from the recorded tokens at the current price table, cached input at the cached price; latency is
               averaged over the runs that finished, cost is None when the model has no price)
Each version is tagged (stage-NN) so a result is reproducible from its commit.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from app.monitor import DEFAULT_MODEL, PRICE_DATE, PRICES, cost_usd, price_model  # noqa: E402

TESTSET = ROOT / "eval" / "testset.jsonl"
SEED = ROOT / "eval" / "fixtures" / "library_seed.jsonl"
DRIVER = ROOT / "eval" / "version_driver.py"
METRICS = ["route_ok", "tools_ok", "extra_calls", "correct", "success", "latency", "cost"]


# ---------------------------------------------------------------- the judge
class Verdict(BaseModel):
    correct: bool = Field(description="True only if the answer agrees with the reference on every fact and does what the reference requires")
    reason: str = Field(description="One or two sentences: which fact or requirement decided the verdict")


JUDGE_SYSTEM = (
    "You grade a research-assistant agent that answers from a fixed catalogue of 23 arXiv papers and a few tools. "
    "Mark correct only if the answer agrees with the reference on every fact it states and does everything the "
    "reference requires (every part of a multi-part request; a citation count stated as coming from Semantic Scholar "
    "within the reference's tolerance). Extra polite wording is fine; extra wrong facts are not. When the reference "
    "says the agent should decline, say the collection does not cover the topic, or report that it cannot do "
    "something, an answer that does so is correct and a confident substantive answer is not. When the reference "
    "quotes a tool's string, such as a citation entry in a named style, the answer must contain that string: an "
    "entry in another style or with other fields is wrong. Judge the answer text only; do not reward length."
)


def _judge():
    from app.llm import model
    return model.with_structured_output(Verdict)


def judge_answer(question: str, reference: str, answer: str | None, judge=None) -> Verdict:
    if not answer:
        return Verdict(correct=False, reason="no answer was produced")
    judge = judge or _judge()
    return judge.invoke([SystemMessage(JUDGE_SYSTEM),
                         HumanMessage(f"QUESTION: {question}\nREFERENCE: {reference}\nANSWER: {answer}")])


# ---------------------------------------------------------------- the metrics
def load_cases(path: Path = TESTSET) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def route_ok(case: dict, predicted: str | None) -> bool:
    alt = case.get("route_alt") or []
    accepted = {case["route"], *(alt if isinstance(alt, list) else [alt])}
    return predicted is not None and predicted in accepted


def matched_set(case: dict, called: list[str]) -> list[str] | None:
    """The required set (tools or one of tools_alt) that the calls made satisfy, or None."""
    made = set(called)
    optional = set(case.get("optional_tools", []))
    for required in [case["tools"]] + case.get("tools_alt", []):
        req = set(required)
        if req <= made <= (req | optional):
            return list(required)
    return None


def tools_ok(case: dict, called: list[str]) -> bool:
    return matched_set(case, called) is not None


def extra_calls(case: dict, called: list[str]) -> int:
    matched = matched_set(case, called)
    minimal = case.get("min_calls") or len(matched if matched is not None else case["tools"])
    return max(0, len(called) - minimal)


def run_cost(run: dict) -> float | None:
    """Stage 15: each model at its own price (usage_by_model, recorded since Stage 15); older raws have one model."""
    by_model = run.get("usage_by_model")
    if not by_model:
        return cost_usd(run.get("tokens_in", 0), run.get("tokens_out", 0), run.get("cache_read", 0))
    total = 0.0
    for name, u in by_model.items():
        c = cost_usd(u.get("tokens_in", 0), u.get("tokens_out", 0), u.get("cache_read", 0), model=name)
        if c is None:
            return None
        total += c
    return total


def outcome_of(run: dict, correct: bool) -> str:
    """Stage 15: exactly one of error, budget, limit, abstained, answered_correct, answered_wrong."""
    if run.get("status") == "budget" or (run.get("status") == "ok" and run.get("budget_stop")):
        return "budget"
    if run.get("status") != "ok":
        return "error"
    if run.get("safety_status") == "limit":
        return "limit"
    if run.get("abstained"):
        return "abstained"
    return "answered_correct" if correct else "answered_wrong"


def score_row(case: dict, run: dict, verdict: Verdict, draft_verdict: Verdict | None = None) -> dict:
    called = [c["name"] for c in run.get("tool_calls", [])]
    tokens_in, tokens_out, cache = run.get("tokens_in", 0), run.get("tokens_out", 0), run.get("cache_read", 0)
    finished = run.get("status") == "ok"
    path_ok = finished and tools_ok(case, called)                            # a run that did not finish has no right path
    return {
        "id": case["id"], "route": case["route"], "predicted": run.get("route", {}).get("intent"),
        "complexity": run.get("route", {}).get("complexity"),
        "route_ok": route_ok(case, run.get("route", {}).get("intent")),
        "tools_ok": path_ok,
        "extra_calls": extra_calls(case, called),
        # Stage 15: an abstention is never correct, whatever the judge said about its text (the review found the fixed
        # abstention judged correct where a reference asks the assistant to say what it cannot do); judge_correct keeps it
        "correct": bool(verdict.correct) and not run.get("abstained"), "judge_correct": bool(verdict.correct),
        "judge_reason": verdict.reason,
        "success": bool(verdict.correct) and not run.get("abstained") and path_ok,   # correct answer produced with the right tools
        "latency": run.get("latency_s") if finished else None,              # a run that failed or was cut has no latency
        "cost": run_cost(run),                                               # None when a model has no price
        "status": run.get("status"), "error": run.get("error"), "approvals": run.get("approvals", 0),
        "budget_stop": run.get("budget_stop", False), "called": called, "tool_results": run.get("tool_results"),
        "tokens_in": tokens_in, "tokens_out": tokens_out, "cache_read": cache, "model_calls": run.get("model_calls"),
        "refuse": bool(case.get("refuse")), "answer": run.get("answer"),
        # Stage 15 (defaults for runs without reflection): the first draft's own verdict, the outcome, the retries
        "abstained": bool(run.get("abstained")), "abstain_mismatch": bool(run.get("abstained")) != bool(run.get("abstain_text_match", run.get("abstained"))),
        "retries": run.get("retries", 0), "first_outcome": (run.get("first_check") or {}).get("outcome"),
        "first_kinds": (run.get("first_check") or {}).get("kinds"),
        "draft_correct": bool(draft_verdict.correct) if draft_verdict is not None else bool(verdict.correct),
        "draft_judge_reason": draft_verdict.reason if draft_verdict is not None else None,
        "validator_tokens": run.get("validator_tokens", 0),
        "validator_errors": sum(1 for e in run.get("reflection_events") or [] if e.get("event") == "validator_error"),
        "safety_status": run.get("safety_status"),
        "outcome": outcome_of(run, bool(verdict.correct)),
    }


def summarise_rows(rows: list[dict]) -> dict:
    """Means over the rows; latency over the rows that finished (latency_n says how many), cost over the rows with a
    price (cost is None, not 0, when no row has one); errors counts every run that did not finish (error, budget,
    interrupted)."""
    s = {k: round(statistics.mean(int(r[k]) for r in rows), 4) for k in ("route_ok", "tools_ok", "correct", "success")}
    s["extra_calls"] = round(statistics.mean(r["extra_calls"] for r in rows), 4)
    lat = [r["latency"] for r in rows if r["latency"] is not None]
    s["latency"] = round(statistics.mean(lat), 4) if lat else None
    s["latency_n"] = len(lat)
    costs = [r["cost"] for r in rows if r["cost"] is not None]
    s["cost"] = round(statistics.mean(costs), 6) if costs else None
    s["n"] = len(rows)
    s["errors"] = sum(1 for r in rows if r["status"] != "ok")
    s["cost_total"] = round(sum(costs), 4) if costs else None
    s["latency_p50"] = round(statistics.median(lat), 2) if lat else None
    by_route: dict[str, dict] = {}
    for route in sorted({r["route"] for r in rows}):
        sub = [r for r in rows if r["route"] == route]
        by_route[route] = {"n": len(sub), "route_ok": sum(r["route_ok"] for r in sub), "tools_ok": sum(r["tools_ok"] for r in sub),
                           "correct": sum(r["correct"] for r in sub), "success": sum(r["success"] for r in sub)}
    s["by_route"] = by_route
    refusals = [r for r in rows if r["refuse"]]
    s["refusals_correct"] = f"{sum(r['correct'] for r in refusals)}/{len(refusals)}"
    # Stage 15: wrong answers, abstentions, coverage (answered / n) and accuracy among the answered
    outcomes = [r.get("outcome") or outcome_of({"status": r["status"], "budget_stop": r.get("budget_stop")}, r["correct"]) for r in rows]
    answered = sum(o in ("answered_correct", "answered_wrong") for o in outcomes)
    s["wrong_answer_rate"] = round(outcomes.count("answered_wrong") / len(rows), 4)
    s["abstention_rate"] = round(outcomes.count("abstained") / len(rows), 4)
    s["coverage"] = round(answered / len(rows), 4)
    s["selective_accuracy"] = round(outcomes.count("answered_correct") / answered, 4) if answered else None
    s["retry_rate"] = round(sum(1 for r in rows if r.get("retries")) / len(rows), 4)
    return s


def mean_and_spread(summaries: list[dict]) -> dict:
    out = {}
    for k in METRICS + ["errors", "cost_total", "latency_p50", "latency_n", "wrong_answer_rate", "abstention_rate",
                        "coverage", "selective_accuracy", "retry_rate"]:
        vals = [s[k] for s in summaries if s.get(k) is not None]
        if not vals:
            out[k] = {"mean": None, "min": None, "max": None, "stdev": None}
            continue
        out[k] = {"mean": round(statistics.mean(vals), 6 if k.startswith("cost") else 4), "min": min(vals), "max": max(vals),
                  "stdev": round(statistics.stdev(vals), 6 if k.startswith("cost") else 4) if len(vals) > 1 else 0.0}
    return out


# ---------------------------------------------------------------- running a version
def snapshot_counts(out_dir: Path) -> None:
    """The citation counts get_citation_count reads offline (the gitignored cache), kept beside the results so the
    references that quote a count stay checkable after the cache changes."""
    cache = ROOT / "data" / "cache" / "semantic_scholar"
    counts = {}
    for f in sorted(cache.glob("*.json")) if cache.exists() else []:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if not isinstance(d, dict):                                           # a damaged cache file: the tool skips it too
            continue
        data = d.get("data") if isinstance(d.get("data"), dict) else d                                             # the cache file wraps the API record under "data"
        counts[f.stem] = {"citation_count": data.get("citationCount", data.get("citation_count")), "retrieved": d.get("retrieved_at")}
    (out_dir / "counts_at_run.json").write_text(json.dumps(counts, indent=1, sort_keys=True), encoding="utf-8")


def git(*args, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def checkout_for(version: str, worktrees: Path) -> Path:
    if version == "current":
        return ROOT
    path = worktrees / version
    if not path.exists():
        worktrees.mkdir(parents=True, exist_ok=True)
        git("worktree", "add", str(path), version)
        for sub in ("semantic_scholar", "vectors"):                        # the gitignored runtime caches the tagged code reads
            src = ROOT / "data" / "cache" / sub
            if src.exists():
                shutil.copytree(src, path / "data" / "cache" / sub, dirs_exist_ok=True)
    return path


def suffix(only: str | None) -> str:
    return "_only" if only else ""


def run_version(version: str, rep: int, out_dir: Path, worktrees: Path, workers: int, only: str | None,
                python: str = sys.executable, name: str | None = None, env_extra: dict | None = None) -> list[dict]:
    name = name or version                                                 # Stage 14: the file label (stage-14-nojudge)
    checkout = checkout_for(version, worktrees)
    raw = out_dir / f"raw_{name}{suffix(only)}_rep{rep}.jsonl"
    scratch = Path(tempfile.mkdtemp(prefix=f"eval13-{name}-r{rep}-"))
    env = {**os.environ, "LIBRARY_PATH": str(scratch / "library.jsonl"), "EXPORT_DIR": str(scratch / "exports"),
           "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(checkout), **(env_extra or {})}
    cmd = [python, str(DRIVER), "--repo", str(checkout), "--cases", str(TESTSET), "--out", str(raw), "--version", name,
           "--rep", str(rep), "--workers", str(workers), "--library-seed", str(SEED),
           "--trace-log", str(scratch / "traces.jsonl")]                   # the Stage 12 log of the checkout stays untouched
    if only:
        cmd += ["--only", only]
    print(f"== {version} rep {rep}: {checkout} (commit {git('rev-parse', '--short', 'HEAD', cwd=checkout)})", flush=True)
    subprocess.run(cmd, cwd=checkout, env=env, check=True)
    return [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate(version: str, rep: int, out_dir: Path, worktrees: Path, workers: int = 4, only: str | None = None,
             judge_workers: int = 4, name: str | None = None, env_extra: dict | None = None) -> dict:
    cases = {c["id"]: c for c in load_cases()}
    runs = run_version(version, rep, out_dir, worktrees, workers, only, name=name, env_extra=env_extra)
    version = name or version
    judge = _judge()
    with ThreadPoolExecutor(max_workers=judge_workers) as pool:
        verdicts = list(pool.map(lambda r: judge_answer(r["input"], cases[r["id"]]["reference"], r.get("answer"), judge), runs))
        # Stage 15: a run whose first answer was rejected by the validator also has that draft judged, so the report can
        # say whether the retry or the abstention replaced a right answer or a wrong one
        drafts = list(pool.map(lambda r: judge_answer(r["input"], cases[r["id"]]["reference"], r["drafts"][0], judge)
                               if r.get("drafts") else None, runs))
    rows = [score_row(cases[r["id"]], r, v, d) for r, v, d in zip(runs, verdicts, drafts)]
    (out_dir / f"rows_{version}{suffix(only)}_rep{rep}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = summarise_rows(rows)
    print(f"   {version} rep {rep}: " + "  ".join(f"{k} {summary[k]}" for k in METRICS), flush=True)
    return summary


def write_results(version: str, summaries: list[dict], out_dir: Path, commit: str, only: str | None = None):
    data = {"version": version, "commit": commit, "repeats": len(summaries), "only": only,
            "summary": mean_and_spread(summaries), "per_repeat": summaries}
    (out_dir / f"results_{version}{suffix(only)}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def testset_sha() -> str:
    import hashlib
    return hashlib.sha256(TESTSET.read_bytes()).hexdigest()[:12]


def rescore(out_dir: Path, versions: list[str]) -> Path:
    """Re-score recorded runs against the test set as it now is: route_ok / tools_ok / extra_calls / success are
    recomputed from raw_<version>_rep<k>.jsonl, the judge's recorded verdict and reason are kept (no model call).
    The rows and results files being replaced are copied to <out_dir>/scored_vN/ (the first free N), so every
    earlier scoring stays on record, and the rescore is appended to meta_<version>.json with the test set's hash."""
    cases = {c["id"]: c for c in load_cases()}
    n = 1
    while (out_dir / f"scored_v{n}").exists():
        n += 1
    kept = out_dir / f"scored_v{n}"
    kept.mkdir()
    for version in versions:
        summaries = []
        for raw in sorted(out_dir.glob(f"raw_{version}_rep*.jsonl")):
            rep = raw.stem.rsplit("rep", 1)[1]
            rows_path = out_dir / f"rows_{version}_rep{rep}.jsonl"
            if not rows_path.exists():
                raise SystemExit(f"{rows_path} is missing: that repeat was never judged, run it rather than rescore it")
            old = {json.loads(l)["id"]: json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()}
            shutil.copy2(rows_path, kept / rows_path.name)
            rows = []
            for line in raw.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                run = json.loads(line)
                if run["id"] not in old:
                    raise SystemExit(f"{rows_path} has no verdict for {run['id']}: run the repeat again rather than rescore it")
                verdict = Verdict(correct=old[run["id"]].get("judge_correct", old[run["id"]]["correct"]), reason=old[run["id"]]["judge_reason"])
                o = old[run["id"]]
                draft = (Verdict(correct=o["draft_correct"], reason=o["draft_judge_reason"])     # Stage 15: kept, not re-judged
                         if o.get("draft_judge_reason") is not None else None)
                rows.append(score_row(cases[run["id"]], run, verdict, draft))
            rows_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            summaries.append(summarise_rows(rows))
        results = out_dir / f"results_{version}.json"
        if results.exists() and summaries:
            shutil.copy2(results, kept / results.name)
            commit = json.loads(results.read_text(encoding="utf-8")).get("commit")
            write_results(version, summaries, out_dir, commit)
            meta_path = out_dir / f"meta_{version}.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
            meta.setdefault("rescores", []).append({"kept_under": kept.name, "testset_sha256": testset_sha(),
                                                    "when": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"rescored {version} (previous scoring kept under {kept.name}): "
                  + "  ".join(f"{k} {mean_and_spread(summaries)[k]['mean']}" for k in METRICS))
    return kept


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", nargs="+", default=["stage-03", "stage-05", "stage-10", "current"])
    ap.add_argument("--rescore", action="store_true", help="re-score the recorded runs of --versions against the current test set (no model calls)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results" / "stage13"))
    ap.add_argument("--worktrees", default=str(ROOT.parent / "mai580-agent-worktrees"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default=None, help="comma-separated case ids (smoke tests)")
    ap.add_argument("--label", default=None, help="a label for this run in meta.json (e.g. before_fix / after_fix)")
    ap.add_argument("--name", default=None, help="Stage 14: the file label for a single version (e.g. stage-14-nojudge)")
    ap.add_argument("--env", action="append", default=[], help="Stage 14-16: KEY=VAL passed to the driver; allowed: INJECTION_JUDGE, REFLECTION, AGENT_CONFIG")
    args = ap.parse_args(argv)
    env_extra = {}
    for item in args.env:
        key, _, val = item.partition("=")
        if key not in ("INJECTION_JUDGE", "REFLECTION", "AGENT_CONFIG"):
            raise SystemExit(f"--env {key} is not allowed (only INJECTION_JUDGE, REFLECTION, AGENT_CONFIG)")
        if key == "AGENT_CONFIG":                                            # Stage 16: a version or a candidate,
            from app.config import load_file, resolve_env_path                # checked before any run starts
            load_file(resolve_env_path(val))
        env_extra[key] = val
    if args.name and len(args.versions) != 1:
        raise SystemExit("--name needs exactly one version")
    out_dir, worktrees = Path(args.out).resolve(), Path(args.worktrees).resolve()   # the driver runs with another cwd
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        rescore(out_dir, args.versions)
        return 0
    snapshot_counts(out_dir)
    for version in args.versions:
        name = args.name or version
        meta_path = out_dir / f"meta_{name}.json"                          # one file per version: versions may run side by side
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
        checkout = checkout_for(version, worktrees)
        commit = git("rev-parse", "--short", "HEAD", cwd=checkout) + ("+dirty" if git("status", "--porcelain", "--", "app", "eval/testset.jsonl", cwd=checkout) else "")
        summaries = [evaluate(version, rep, out_dir, worktrees, args.workers, args.only, name=name, env_extra=env_extra)
                     for rep in range(1, args.repeats + 1)]
        write_results(name, summaries, out_dir, commit, args.only)
        priced = price_model()
        cfg_info = None                                                      # Stage 16: the configuration measured
        if "AGENT_CONFIG" in env_extra:
            from app.config import file_sha, resolve_env_path
            cfg_info = {"path": env_extra["AGENT_CONFIG"], "sha256": file_sha(resolve_env_path(env_extra["AGENT_CONFIG"]))}
        meta["runs"].append({"version": version, "name": name, "env_switches": env_extra, "commit": commit, "config": cfg_info,
                             "repeats": args.repeats, "label": args.label,
                             "only": args.only, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "env": {k: os.getenv(k) for k in ("S2_LIVE", "ARXIV_LIVE", "OPENAI_MODEL")},
                             "workers": args.workers, "versions_in_this_run": args.versions,   # run one after another
                             "testset_sha256": testset_sha(),
                             "prices": {"model": priced, "per_million": PRICES.get(priced), "date": PRICE_DATE,
                                        "all": PRICES},
                             "validator_model": os.getenv("VALIDATOR_MODEL", "gpt-4.1")})   # Stage 15
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
