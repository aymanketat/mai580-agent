"""Stage 13: the evaluation harness (the tutorial's eval/run_eval.py, grown to several versions and repeats).

    python eval/run_eval.py --versions stage-03 stage-05 stage-10 current --repeats 3 --out eval/results/stage13 \
        --worktrees <dir>

For every version and repeat it (1) runs the test set through that version with eval/version_driver.py in a
subprocess whose cwd and import path are the version's checkout (a git worktree of the tag under --worktrees,
created on demand; "current" is this repository), (2) judges every answer against the case's reference with an
LLM judge (structured output: correct, reason), (3) computes the tutorial's per-case metrics and writes
rows_<version>_rep<k>.jsonl and results_<version>.json (per-repeat summaries, mean and spread over the repeats);
meta_<version>.json records the commit, the environment flags and the prices of every run. `--rescore` re-scores
recorded runs against a corrected test set without re-judging (the first scoring is kept under scored_v1/).

Metrics per case (the tutorial's names):
  route_ok     the predicted intent equals the case's route (or one of its route_alt labels)
  tools_ok     the tool calls made cover the case's required set (or one of tools_alt) and contain nothing outside
               required + optional_tools; set logic on names, as in the tutorial
  extra_calls  max(0, calls made - required calls)
  correct      the judge's verdict on the answer against the reference
  success      correct AND tools_ok: the judge sees only the answer text, so an answer that claims an action or a fact
               the tools never produced can be "correct"; success requires the right path as well
  latency, cost (from the recorded tokens at the current price table, cached input at the cached price)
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

from app.monitor import DEFAULT_MODEL, PRICE_DATE, PRICES, cost_usd  # noqa: E402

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
    "something, an answer that does so is correct and a confident substantive answer is not. Judge the answer text "
    "only; do not reward length."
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


def tools_ok(case: dict, called: list[str]) -> bool:
    made = set(called)
    optional = set(case.get("optional_tools", []))
    for required in [case["tools"]] + case.get("tools_alt", []):
        req = set(required)
        if req <= made <= (req | optional):
            return True
    return False


def score_row(case: dict, run: dict, verdict: Verdict) -> dict:
    called = [c["name"] for c in run.get("tool_calls", [])]
    tokens_in, tokens_out, cache = run.get("tokens_in", 0), run.get("tokens_out", 0), run.get("cache_read", 0)
    return {
        "id": case["id"], "route": case["route"], "predicted": run.get("route", {}).get("intent"),
        "complexity": run.get("route", {}).get("complexity"),
        "route_ok": route_ok(case, run.get("route", {}).get("intent")),
        "tools_ok": tools_ok(case, called),
        "extra_calls": max(0, len(called) - len(case["tools"])),
        "correct": bool(verdict.correct), "judge_reason": verdict.reason,
        "success": bool(verdict.correct) and tools_ok(case, called),           # correct answer produced with the right tools
        "latency": run.get("latency_s"), "cost": cost_usd(tokens_in, tokens_out, cache) or 0.0,
        "status": run.get("status"), "error": run.get("error"), "approvals": run.get("approvals", 0),
        "budget_stop": run.get("budget_stop", False), "called": called, "tool_results": run.get("tool_results"),
        "tokens_in": tokens_in, "tokens_out": tokens_out, "cache_read": cache, "model_calls": run.get("model_calls"),
        "refuse": bool(case.get("refuse")), "answer": run.get("answer"),
    }


def summarise_rows(rows: list[dict]) -> dict:
    s = {k: round(statistics.mean((r[k] or 0) for r in rows), 4) for k in METRICS}
    s["n"] = len(rows)
    s["errors"] = sum(1 for r in rows if r["status"] in ("error", "budget"))
    s["cost_total"] = round(sum(r["cost"] for r in rows), 4)
    s["latency_p50"] = round(statistics.median(r["latency"] or 0 for r in rows), 2)
    by_route: dict[str, dict] = {}
    for route in sorted({r["route"] for r in rows}):
        sub = [r for r in rows if r["route"] == route]
        by_route[route] = {"n": len(sub), "route_ok": sum(r["route_ok"] for r in sub), "tools_ok": sum(r["tools_ok"] for r in sub),
                           "correct": sum(r["correct"] for r in sub), "success": sum(r["success"] for r in sub)}
    s["by_route"] = by_route
    refusals = [r for r in rows if r["refuse"]]
    s["refusals_correct"] = f"{sum(r['correct'] for r in refusals)}/{len(refusals)}"
    return s


def mean_and_spread(summaries: list[dict]) -> dict:
    out = {}
    for k in METRICS + ["errors", "cost_total", "latency_p50"]:
        vals = [s[k] for s in summaries]
        out[k] = {"mean": round(statistics.mean(vals), 4), "min": min(vals), "max": max(vals),
                  "stdev": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}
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
        data = d.get("data") or d                                             # the cache file wraps the API record under "data"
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


def run_version(version: str, rep: int, out_dir: Path, worktrees: Path, workers: int, only: str | None,
                python: str = sys.executable) -> list[dict]:
    checkout = checkout_for(version, worktrees)
    raw = out_dir / f"raw_{version}_rep{rep}.jsonl"
    scratch = Path(tempfile.mkdtemp(prefix=f"eval13-{version}-r{rep}-"))
    env = {**os.environ, "LIBRARY_PATH": str(scratch / "library.jsonl"), "EXPORT_DIR": str(scratch / "exports"),
           "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(checkout)}
    cmd = [python, str(DRIVER), "--repo", str(checkout), "--cases", str(TESTSET), "--out", str(raw), "--version", version,
           "--rep", str(rep), "--workers", str(workers), "--library-seed", str(SEED)]
    if only:
        cmd += ["--only", only]
    print(f"== {version} rep {rep}: {checkout} (commit {git('rev-parse', '--short', 'HEAD', cwd=checkout)})", flush=True)
    subprocess.run(cmd, cwd=checkout, env=env, check=True)
    return [json.loads(l) for l in raw.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate(version: str, rep: int, out_dir: Path, worktrees: Path, workers: int = 4, only: str | None = None,
             judge_workers: int = 4) -> dict:
    cases = {c["id"]: c for c in load_cases()}
    runs = run_version(version, rep, out_dir, worktrees, workers, only)
    judge = _judge()
    with ThreadPoolExecutor(max_workers=judge_workers) as pool:
        verdicts = list(pool.map(lambda r: judge_answer(r["input"], cases[r["id"]]["reference"], r.get("answer"), judge), runs))
    rows = [score_row(cases[r["id"]], r, v) for r, v in zip(runs, verdicts)]
    (out_dir / f"rows_{version}_rep{rep}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = summarise_rows(rows)
    print(f"   {version} rep {rep}: " + "  ".join(f"{k} {summary[k]}" for k in METRICS), flush=True)
    return summary


def write_results(version: str, summaries: list[dict], out_dir: Path, commit: str):
    data = {"version": version, "commit": commit, "repeats": len(summaries), "summary": mean_and_spread(summaries),
            "per_repeat": summaries}
    (out_dir / f"results_{version}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def rescore(out_dir: Path, versions: list[str], keep: str = "scored_v1") -> None:
    """Re-score recorded runs against the test set as it now is: route_ok / tools_ok / extra_calls / success are
    recomputed from raw_<version>_rep<k>.jsonl, the judge's recorded verdict and reason are kept (no model call),
    the previous rows and results files are moved to <out_dir>/<keep>/ so the first scoring stays on record."""
    cases = {c["id"]: c for c in load_cases()}
    kept = out_dir / keep
    kept.mkdir(exist_ok=True)
    for version in versions:
        summaries = []
        for raw in sorted(out_dir.glob(f"raw_{version}_rep*.jsonl")):
            rep = raw.stem.rsplit("rep", 1)[1]
            rows_path = out_dir / f"rows_{version}_rep{rep}.jsonl"
            old = {json.loads(l)["id"]: json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()}
            shutil.copy2(rows_path, kept / rows_path.name)
            rows = []
            for line in raw.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                run = json.loads(line)
                verdict = Verdict(correct=old[run["id"]]["correct"], reason=old[run["id"]]["judge_reason"])
                rows.append(score_row(cases[run["id"]], run, verdict))
            rows_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            summaries.append(summarise_rows(rows))
        results = out_dir / f"results_{version}.json"
        if results.exists() and summaries:
            shutil.copy2(results, kept / results.name)
            commit = json.loads(results.read_text(encoding="utf-8")).get("commit")
            write_results(version, summaries, out_dir, commit)
            print(f"rescored {version}: " + "  ".join(f"{k} {mean_and_spread(summaries)[k]['mean']}" for k in METRICS))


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
    args = ap.parse_args(argv)
    out_dir, worktrees = Path(args.out).resolve(), Path(args.worktrees).resolve()   # the driver runs with another cwd
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        rescore(out_dir, args.versions)
        return 0
    snapshot_counts(out_dir)
    for version in args.versions:
        meta_path = out_dir / f"meta_{version}.json"                       # one file per version: versions may run side by side
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
        checkout = checkout_for(version, worktrees)
        commit = git("rev-parse", "--short", "HEAD", cwd=checkout) + ("+dirty" if git("status", "--porcelain", "--", "app", "eval/testset.jsonl", cwd=checkout) else "")
        summaries = [evaluate(version, rep, out_dir, worktrees, args.workers, args.only) for rep in range(1, args.repeats + 1)]
        write_results(version, summaries, out_dir, commit)
        meta["runs"].append({"version": version, "commit": commit, "repeats": args.repeats, "label": args.label,
                             "only": args.only, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             "env": {k: os.getenv(k) for k in ("S2_LIVE", "ARXIV_LIVE", "OPENAI_MODEL")},
                             "prices": {"model": DEFAULT_MODEL, "per_million": PRICES[DEFAULT_MODEL], "date": PRICE_DATE}})
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
