"""Stage 11: the complexity router on the Stage 11 request set under the Stage 10 guide (v4) and the
Stage 11 guide (v5), three repeats each.

    python scripts/stage11_router_check.py eval/stage11_requests.jsonl eval/results/stage11/router_v4_v5.json

Every action request must reach the agent loop (the only route with tools), so a 'simple' or
'predictable' label on a yes-row is a missed action by routing. v4 is read from the stage-10 tag
(git show) so the comparison uses the guide as it was, not a reconstruction.
"""
import ast
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from dotenv import load_dotenv  # noqa: E402
load_dotenv()
from langchain_core.messages import HumanMessage   # noqa: E402
from app import nodes                              # noqa: E402
from app.config import V001                        # noqa: E402  (Stage 16: the guide is set per node, not as a global)

REPEATS = 3


def guide_at(tag: str) -> str:
    src = subprocess.run(["git", "show", f"{tag}:app/nodes.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    m = re.search(r"^COMPLEXITY_GUIDE = (\(.*?\n\))\n", src, re.S | re.M)
    return ast.literal_eval(m.group(1))


def main(src: Path, out: Path) -> None:
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    guides = {"v4 (stage-10)": guide_at("stage-10"), "v5 (stage-11)": nodes.COMPLEXITY_GUIDE}
    assert guides["v4 (stage-10)"] != guides["v5 (stage-11)"]
    results = {name: {} for name in guides}
    for name, text in guides.items():
        # Stage 16: classify_complexity is built from a config, so rebinding nodes.COMPLEXITY_GUIDE would not change it
        node = nodes.make_classify_complexity(V001.model_copy(update={"routing": V001.routing.model_copy(update={"complexity_guide": text})}))
        for r in rows:
            preds = []
            for _ in range(REPEATS):
                res = node({"messages": [HumanMessage(r["text"])]})
                preds.append({"complexity": res.get("complexity"), "intent": res.get("intent")})
            results[name][r["id"]] = preds
            print(f"{name:14s} {r['id']} {r['group']:6s} -> {[p['complexity'] for p in preds]} {[p['intent'] for p in preds]}")
    summary = {}
    for name in guides:
        by_group = {}
        for r in rows:
            preds = [p["complexity"] for p in results[name][r["id"]]]
            maj = Counter(preds).most_common(1)[0][0]
            g = by_group.setdefault(r["group"], {"n": 0, "complex_majority": 0, "stable": 0, "routes": Counter()})
            g["n"] += 1
            g["complex_majority"] += maj == "complex"
            g["stable"] += len(set(preds)) == 1
            g["routes"][maj] += 1
        summary[name] = {k: {**v, "routes": dict(v["routes"])} for k, v in by_group.items()}
    out.write_text(json.dumps({"request_set": str(src), "repeats": REPEATS, "summary": summary, "predictions": results}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
