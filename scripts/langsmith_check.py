"""Stage 12 LangSmith step: send one traced request to LangSmith and record where to find it.

    python scripts/langsmith_check.py ["What is LoRA?"]

Needs, in .env (never committed): LANGSMITH_TRACING=true, LANGSMITH_API_KEY=<your key>, LANGSMITH_PROJECT=mai580-agent
(and LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com for an EU account). The key is never printed or saved.

The request runs through the deployed graph exactly as run.py serves it (config/deployed.json, fresh thread and user,
offline data tools), with the project's own Stage 12 trace written as usual. LangChain sends the same run to LangSmith
in the background; the script waits for it, finds the run by its id and writes eval/results/stage12/langsmith_run.json
(project, run id, URL, times, the local trace summary) so the note can cite it.
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["S2_LIVE"] = "0"
os.environ["ARXIV_LIVE"] = "0"
from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

OUT = ROOT / "eval" / "results" / "stage12" / "langsmith_run.json"


def main() -> int:
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        sys.exit("LANGSMITH_TRACING is not 'true' in .env")
    if not os.getenv("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is empty in .env: create a key at smith.langchain.com (Settings > API Keys) and paste it there")
    project = os.getenv("LANGSMITH_PROJECT") or "default"
    question = sys.argv[1] if len(sys.argv) > 1 else "What is LoRA?"

    from langchain_core.messages import HumanMessage
    from langsmith import Client
    from langchain_core.tracers.langchain import wait_for_all_tracers
    from app.config import load_deployed
    from app.graph import RECURSION_LIMIT, build_graph
    from app.monitor import run_traced
    from app.state import Context

    cfg, sha, path = load_deployed()
    graph = build_graph(config=cfg, config_sha=sha, config_path=path)
    run_id = uuid.uuid4()
    thread = f"langsmith-check-{run_id.hex[:8]}"
    config = {"configurable": {"thread_id": thread}, "recursion_limit": RECURSION_LIMIT, "run_id": run_id,
              "run_name": "mai580 stage 12 langsmith check", "tags": ["stage-12", "langsmith-check"]}
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = run_traced(graph, {"messages": [HumanMessage(question)]}, config,
                        context=Context(user_id=thread, role="student"))
    wait_for_all_tracers()

    client = Client()
    run, err = None, None
    for _ in range(12):                                     # the upload is asynchronous: allow up to about a minute
        try:
            run = client.read_run(run_id)
            break
        except Exception as exc:                            # noqa: BLE001  not there yet
            err = f"{type(exc).__name__}"
            time.sleep(5)
    if run is None:
        sys.exit(f"the run {run_id} did not appear in LangSmith project {project!r} ({err}); check the key and endpoint")
    url = client.get_run_url(run=run, project_name=project)
    out = {"recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "started": started,
           "project": project, "run_id": str(run_id), "run_name": run.name, "url": url,
           "langsmith_status": getattr(run, "status", None), "langsmith_total_tokens": getattr(run, "total_tokens", None),
           "question": question, "config": cfg.version,
           "local_trace": {k: record.get(k) for k in ("status", "route", "latency_s", "tokens_in", "tokens_out", "cost_usd")
                           if isinstance(record, dict)},
           "note": "Open the URL while signed in to the LangSmith account that owns the key; the run is private to that workspace."}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
