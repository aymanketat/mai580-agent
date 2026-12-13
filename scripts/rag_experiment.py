"""Stage 8 experiments.

    python scripts/rag_experiment.py hits       # retrieval hit rate and separation for chunk sizes 400 / 800 / 1600
    python scripts/rag_experiment.py compare    # 15 questions through no RAG, workflow RAG, agentic RAG
    python scripts/rag_experiment.py recount    # recompute the derived columns of a saved compare run (no model calls)
    python scripts/rag_experiment.py trace "question"   # one agentic run, every tool call logged even if the budget stops it

Raw results: eval/results/stage08_hits.json, eval/results/stage08_compare.jsonl,
eval/results/stage08_agentic_trace.json.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.callbacks import UsageMetadataCallbackHandler   # noqa: E402
from langchain_core.messages import HumanMessage                     # noqa: E402
from langgraph.errors import GraphRecursionError                     # noqa: E402
from app.graph import RECURSION_LIMIT, STEP_BUDGET_MESSAGE, build_rag_variant   # noqa: E402
from app.rag import get_store, load_chunks, retrieve_docs            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "results"
QUESTIONS = [json.loads(l) for l in (ROOT / "eval" / "stage08_rag.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
BRACKET_CITATION = re.compile(r"\[(?:arXiv:\s*)?(\d{4}\.\d{4,5})(?:v\d+)?\]")      # [2106.09685] or [arXiv:2106.09685]
ANY_ID = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")                                # an arXiv id anywhere
UNKNOWN = re.compile(r"(does not cover|not covered|(?:do|does) not (?:contain|include)|(?:don't|do not) know|"
                     r"no (?:such )?paper in the collection|not in the collection|has nothing on)", re.I)


def derived(answer: str, source: str | None) -> dict:
    """Columns computed from an answer's text alone, so a saved run can be recounted."""
    cited = sorted(set(BRACKET_CITATION.findall(answer)))
    mentioned = sorted(set(ANY_ID.findall(answer)))
    return {"cited": cited, "mentioned_ids": mentioned,
            "cites_expected": (source in cited) if source else None,
            "mentions_expected": (source in mentioned) if source else None,
            "says_unknown": bool(UNKNOWN.search(answer))}


def hits():
    """hit@4 / hit@1 on the 14 in-corpus questions, plus separation: the top score minus the best
    score of any OTHER paper over the whole index (not only the top 4), so every question counts."""
    results = {}
    for size, overlap in ((400, 80), (800, 150), (1600, 300)):
        store = get_store(size, overlap)
        n_chunks = len(load_chunks(size=size, overlap=overlap))
        rows = []
        for q in QUESTIONS:
            if not q["in_corpus"]:
                continue
            ranked = retrieve_docs(q["text"], k=n_chunks, size=size, overlap=overlap)   # the whole index, ranked
            top4 = [d["source"] for d in ranked[:4]]
            best_other = next((d["score"] for d in ranked if d["source"] != q["source"]), None)
            rows.append({"text": q["text"], "expected": q["source"], "top4": top4, "hit4": q["source"] in top4,
                         "rank": top4.index(q["source"]) + 1 if q["source"] in top4 else None,
                         "top_score": ranked[0]["score"], "top_is_expected": ranked[0]["source"] == q["source"],
                         "best_other_score": best_other,
                         "margin": round(ranked[0]["score"] - best_other, 3) if best_other is not None else None,
                         "expected_chunks_in_top4": top4.count(q["source"])})
        n = len(rows)
        per_doc = {}
        for c in load_chunks(size=size, overlap=overlap):
            per_doc[c.metadata["source"]] = per_doc.get(c.metadata["source"], 0) + 1
        results[f"{size}/{overlap}"] = {
            "chunk_size": size, "overlap": overlap, "chunks": n_chunks,
            "windows_per_document": f"{min(per_doc.values())}-{max(per_doc.values())}", "n": n,
            "hit_at_4": sum(r["hit4"] for r in rows), "hit_at_1": sum(r["top_is_expected"] for r in rows),
            "mean_top_score": round(sum(r["top_score"] for r in rows) / n, 3),
            "mean_margin_all": round(sum(r["margin"] for r in rows) / n, 3),
            "mean_expected_chunks_in_top4": round(sum(r["expected_chunks_in_top4"] for r in rows) / n, 2),
            "rows": rows}
        r = results[f"{size}/{overlap}"]
        print(f"chunk {size:4d}/{overlap:3d}: {n_chunks:3d} chunks ({r['windows_per_document']} per document), hit@4 {r['hit_at_4']}/{n}, "
              f"hit@1 {r['hit_at_1']}/{n}, mean top score {r['mean_top_score']}, mean margin over the best other paper "
              f"(all {n} questions) {r['mean_margin_all']}, expected-paper chunks in the top 4: {r['mean_expected_chunks_in_top4']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stage08_hits.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


def run_variant(graph, text: str) -> tuple[dict, str | None]:
    """Run one variant and keep the last state even when the step budget stops the run."""
    state, error = {"messages": []}, None
    try:
        for state in graph.stream({"messages": [HumanMessage(text)]}, {"recursion_limit": RECURSION_LIMIT},
                                  stream_mode="values"):
            pass
    except GraphRecursionError:
        error = "budget"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return state, error


def compare(kinds=("none", "workflow", "agentic"), out_name="stage08_compare.jsonl"):
    """`compare` runs all three variants; `compare agentic stage08_compare_agentic_v2.jsonl` re-runs one
    column into a separate file (a new run never overwrites the recorded one)."""
    graphs = {kind: build_rag_variant(kind) for kind in kinds}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / out_name
    path.write_text("", encoding="utf-8")                         # written incrementally: a crash loses nothing
    for q in QUESTIONS:
        for kind, graph in graphs.items():
            cb = UsageMetadataCallbackHandler()
            t0 = time.perf_counter()
            graph_cb = graph.with_config({"callbacks": [cb]})
            state, error = run_variant(graph_cb, q["text"])
            last = state["messages"][-1] if state["messages"] else None
            answer = STEP_BUDGET_MESSAGE if error == "budget" else (last.content if last is not None and last.type == "ai" else "")
            tools = [c["name"] for m in state["messages"] for c in (getattr(m, "tool_calls", None) or [])]
            usage = cb.usage_metadata.values()
            row = {**q, "variant": kind, "answer": answer, "error": error, **derived(answer, q["source"]),
                   "tool_calls": tools, "retrieved": [d["source"] for d in state.get("retrieved_docs") or []],
                   "input_tokens": sum(u["input_tokens"] for u in usage),
                   "output_tokens": sum(u["output_tokens"] for u in usage),
                   "latency_s": round(time.perf_counter() - t0, 2)}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{kind:8s}] {q['text'][:60]}… cited={row['cited']} tools={tools} in={row['input_tokens']} "
                  f"unknown={row['says_unknown']} error={error}\n           -> {answer[:150]}")


def recount(name="stage08_compare.jsonl"):
    """Recompute the text-derived columns of a saved compare run and print the summary table."""
    path = OUT / name
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r.update(derived(r["answer"], r["source"]))
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("| variant | [id] cites expected (14) | expected id anywhere (14) | search_abstracts used | no tool call | tool calls (budget run excluded) | input tokens | output | out-of-corpus |")
    for v in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == v]; inc = [r for r in rs if r["in_corpus"]]; oo = [r for r in rs if not r["in_corpus"]][0]
        print(f"| {v} | {sum(r['cites_expected'] for r in inc)}/14 | {sum(r['mentions_expected'] for r in inc)}/14 | "
              f"{sum('search_abstracts' in r['tool_calls'] for r in inc)}/14 | {sum(not r['tool_calls'] for r in inc)}/14 | "
              f"{sum(len(r['tool_calls']) for r in rs)} | {sum(r['input_tokens'] for r in rs)} | {sum(r['output_tokens'] for r in rs)} | "
              f"{'says unknown' if oo['says_unknown'] else ('budget' if oo['error'] else 'answers anyway')} |")


def trace(question: str):
    """One agentic run with every tool call recorded, including runs the step budget stops."""
    graph = build_rag_variant("agentic")
    cb = UsageMetadataCallbackHandler()
    state, error = run_variant(graph.with_config({"callbacks": [cb]}), question)
    calls = [{"name": c["name"], "args": c["args"]} for m in state["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    usage = cb.usage_metadata.values()
    result = {"question": question, "error": error, "tool_calls": calls, "messages": len(state["messages"]),
              "input_tokens": sum(u["input_tokens"] for u in usage), "answer": state["messages"][-1].content if state["messages"] else ""}
    (OUT / "stage08_agentic_trace.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"error={error}, {len(calls)} tool calls, {result['input_tokens']} input tokens")
    for c in calls:
        print("  ", c["name"], c["args"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "trace":
        trace(" ".join(sys.argv[2:]))
    elif cmd == "compare" and len(sys.argv) > 2:
        compare(kinds=(sys.argv[2],), out_name=sys.argv[3])
    elif cmd == "recount" and len(sys.argv) > 2:
        recount(sys.argv[2])
    else:
        {"hits": hits, "compare": compare, "recount": recount}[cmd]()
