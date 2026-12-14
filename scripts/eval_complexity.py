"""Stage 10 classifier evaluation.

  python scripts/eval_complexity.py derive                      -> eval/stage10_tuning_set.jsonl (labels derived from the old sets)
  python scripts/eval_complexity.py run <set.jsonl> <out.json> [--repeats=N]

`derive` builds the tuning set the complexity guide may be tuned on: every old labelled request whose
text is NOT in eval/stage10_requests.jsonl (the held-out measurement set), with a complexity label
derived by rule from the old label (other -> simple; concept and every Stage 8 RAG question ->
predictable; paper_lookup / literature_search / citation and every Stage 4, 5 and 9 request ->
complex; the Stage 1 questions split by hand, listed below). The rule is recorded on every row.
`run` calls the deployed classifier (classify_complexity: one structured-output call that returns the
intent and the level) on each row and reports complexity accuracy and confusion, intent accuracy when
the rows carry an intent label, and per-item predictions; --repeats measures stability.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv  # noqa: E402
load_dotenv()

EVAL = ROOT / "eval"
INTENT_TO_LEVEL = {"other": "simple", "concept": "predictable", "paper_lookup": "complex", "literature_search": "complex",
                   "citation": "complex", "multi_step": "complex"}
# Stage 1's seven questions, labelled by hand (the set predates the intent labels).
STAGE01_BY_HAND = {
    "Can you explain what LoRA does differently": ("predictable", "concept"),
    "Who wrote the original ResNet paper": ("complex", "paper_lookup"),
    "How many citations does 'Attention Is All You Need'": ("complex", "paper_lookup"),
    "Which papers in my saved catalogue": ("complex", "literature_search"),
    "What's the exact arXiv id": ("complex", "paper_lookup"),
    "My name is Sara.": ("simple", "other"),
    "What is my name?": ("simple", "other"),
}


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def derive() -> None:
    held_out = {r["text"].strip().lower() for r in rows(EVAL / "stage10_requests.jsonl")}
    out, skipped = [], Counter()

    def add(text, level, intent, source, rule):
        if text.strip().lower() in held_out:
            skipped[source] += 1
            return
        out.append({"text": text, "complexity": level, "intent": intent, "derived_from": source, "label_rule": rule})

    for r in rows(EVAL / "routing.jsonl"):
        add(r["text"], INTENT_TO_LEVEL[r["label"]], r["label"], "eval/routing.jsonl", f"intent {r['label']} -> {INTENT_TO_LEVEL[r['label']]}")
    for r in rows(EVAL / "stage01_questions.jsonl"):
        for prefix, (level, intent) in STAGE01_BY_HAND.items():
            if r["text"].startswith(prefix):
                add(r["text"], level, intent, "eval/stage01_questions.jsonl", "hand label (see STAGE01_BY_HAND)")
                break
        else:
            raise SystemExit(f"unlabelled Stage 1 question: {r['text']!r}")
    for fn, intent in (("stage04_questions.jsonl", None), ("stage05_multistep.jsonl", "multi_step"), ("stage09_long_requests.jsonl", "multi_step")):
        for r in rows(EVAL / fn):
            add(r["text"], "complex", intent or "paper_lookup", f"eval/{fn}", "needs a catalogue record or tool result -> complex")
    for r in rows(EVAL / "stage08_rag.jsonl"):
        add(r["text"], "predictable", "concept", "eval/stage08_rag.jsonl", "explanation / identification from abstracts -> predictable")
    dst = EVAL / "stage10_tuning_set.jsonl"
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"wrote {len(out)} rows to {dst.relative_to(ROOT)}; by level {dict(Counter(r['complexity'] for r in out))}; "
          f"skipped (held out) {dict(skipped)}")


def run(src: Path, dst: Path, repeats: int) -> None:
    from langchain_core.messages import HumanMessage
    from app.nodes import classify_complexity
    data = rows(src)
    results = []
    for r in data:
        preds = [classify_complexity({"messages": [HumanMessage(r["text"])]}) for _ in range(repeats)]
        levels = [p["complexity"] for p in preds]
        results.append({**r, "predicted": preds[0], "predictions": preds if repeats > 1 else None,
                        "stable": len(set(levels)) == 1 if repeats > 1 else None})
    conf = Counter((r.get("complexity"), r["predicted"]["complexity"]) for r in results if r.get("complexity"))
    n = sum(conf.values()); right = sum(v for (a, b), v in conf.items() if a == b)
    report = {"set": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src), "n": len(results), "repeats": repeats,
              "complexity_accuracy": f"{right}/{n}" if n else None,
              "confusion": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())},
              "downward_misroutes": sum(v for (a, b), v in conf.items() if (a, b) in {("complex", "simple"), ("complex", "predictable"), ("predictable", "simple")}),
              "items": results}
    intent_key = "intent" if any("intent" in r for r in data) else ("label" if any("label" in r for r in data) else None)
    if intent_key:
        ok = sum(r["predicted"]["intent"] == r.get(intent_key) for r in results if r.get(intent_key))
        tot = sum(1 for r in results if r.get(intent_key))
        report["intent_accuracy"] = f"{ok}/{tot}"
    if repeats > 1:
        report["stable_items"] = f"{sum(bool(r['stable']) for r in results)}/{len(results)}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "items"})
    for r in results:
        if r.get("complexity") and r["predicted"]["complexity"] != r["complexity"]:
            print(f"  MISS {r.get('id', '')} {r['complexity']:11s} -> {r['predicted']['complexity']:11s} | {r['text'][:110]}")


if __name__ == "__main__":
    if sys.argv[1] == "derive":
        derive()
    elif sys.argv[1] == "run":
        reps = next((int(a.split("=", 1)[1]) for a in sys.argv[4:] if a.startswith("--repeats")), 1)
        run(Path(sys.argv[2]), Path(sys.argv[3]), reps)
    else:
        sys.exit(__doc__)
