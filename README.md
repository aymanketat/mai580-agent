# mai580-agent — Research Assistant

MAI 580 course project (Use Case B). A LangGraph agent that answers questions about
machine-learning papers: it finds papers in a local catalogue, returns records and citations,
checks references a student quotes, and reports Semantic Scholar citation counts. The agent is
grown stage by stage following the course tutorial; **Stages 1–16 are complete** (tags `stage-01`
to `stage-16`). Stage 16 (controlled self-improvement): versioned config `config/v001.json`,
the improvement graph in `improve/` (propose → test → gate → human approval → deploy, with rollback), with the loop
code frozen as tag `stage-16-loop` before the cycles ran. The loop ran the pre-registered maximum of three tested cycles (`improve/prereg.md`, `improve/log.jsonl`); all three
candidates were rejected by the gate, so v001 remains deployed. Details are in `notes/M4_detailed.md`.

## What is implemented (Stages 1–16)

| stage | graph | what it adds |
|---|---|---|
| 1 | `START → model → END` | one `State` (`messages` with the `add_messages` reducer) |
| 2 | `analyze → generate → review` | focused prompts sharing data through state fields (kept as `build_workflow()`) |
| 3 | `classify` → answer nodes | structured-output router over `paper_lookup / literature_search / citation / concept / other` |
| 4 | router + `agent → tools → final_answer` | tools `search_papers`, `get_paper`, `format_citation` (one tool round) |
| 5 | router + `agent ⇄ tools` | the ReAct loop with `recursion_limit = 12`; tools `get_citation_count`, `check_citation` |
| 6 | same graph + checkpointer | threads (`thread_id`), SQLite persistence in `run.py`, message trimming before the model |
| 7 | `load_profile` → … → `remember` + store | a profile per user (`name`, `topic`, `papers_read`, `preferences`) in a store keyed by the `user_id` from the runtime context; SQLite store in `run.py`, `/profile`, `/forget` |
| 8 | `concept` → `retrieve` → `grounded_answer` | retrieval over the paper corpus (`data/papers/*.md`, embeddings `text-embedding-3-small`, in-memory vector store cached on disk); answers cite `[arxiv_id]` or say the collection does not cover it; `search_abstracts` tool for the agent (agentic RAG) |
| 9 | `multi_step` → `plan_execute` (`planner → executor → replanner`) | plan-then-execute for long requests: the planner writes at most 5 steps, each step runs the Stage 5 loop on its own (3 tool rounds), the replanner lists uncovered parts and finishes or revises the plan; a provenance guard re-adds a skipped `format_citation` / `get_citation_count` / `check_citation` step; the planner graph runs inside one node on a fresh state per request |
| 10 | `load_profile → classify_complexity → {direct_answer \| workflow \| agent} → remember` | a complexity router replaces the intent router: one structured-output call returns the intent (kept for the record) and a level — `simple` (one model call), `predictable` (Stage 8 retrieve → grounded answer), `complex` (the Stage 5 loop, six tools, five rounds; or the Stage 9 planner with `build_graph(complex_route="planner")`). Each architecture is a compiled subgraph over the one `State`; the loop runs inside a wrapper node with its own budget (`AGENT_LIMIT = 12`) so a budget stop never aborts the run. `build_version(name)` builds the experiment's systems (direct, workflow, agent, planner, hybrid) without memory nodes |
| 11 | loop: `agent → approval → tools` | human oversight: three write tools (`save_to_library`, `remove_from_library`, `export_bibliography`; `list_library` reads) listed in `WRITE_TOOLS`; `route_after_agent` sends any batch with a write call to the `approval` node, which pauses the graph with `interrupt()` and resumes on `Command(resume={"action": approve \| reject \| edit})`; the loop inherits the main graph's checkpointer so a pending approval survives a restart; `run.py` shows the actions and takes approve / reject / edit / later |
| 12 | same graph, every run traced | monitoring (`app/monitor.py`): `run_traced` streams a run (`stream_mode=["updates", "custom", "values"]`, subgraphs included) and appends one JSON line per run to the trace log — nodes in finishing order with their wall time, every model and tool call attributed to its node (a callback handler, so the classifier's and the extractor's structured-output calls count too), custom events (`emit()`: retrieval, approval requested / decided, Semantic Scholar retry, budget exhausted, classifier fallback, memory not updated), tokens, latency, cost (cached input at the cached price), route, status `ok / interrupted / budget / error / aborted`, answer, and for a failed run the node that raised. `run.py` runs every turn, approval decision and cut-off continuation through it; `eval/summary.py` reads the log (runs, error rate, runs with a tool error, runs the loop budget stopped, p50/p95 latency, mean cost, top tools, routes, wall time per node, the slowest node, the most expensive request, the failures with the node that raised); LangSmith tracing by environment variables |
| 13 | same graph | evaluation (`eval/`): a 48-case test set with expected route, tools and reference (`testset.jsonl`, six refusal cases, every route and tool covered), a harness that runs any tagged version in its own worktree (`run_eval.py`, `version_driver.py`: approvals answered, library cases on a seeded temporary library), an LLM judge (`Verdict(correct, reason)` from the reference and the answer text), deterministic trajectory metrics (`route_ok`, `tools_ok`, `extra_calls`, `success` = correct and `tools_ok`), three repeats with mean and spread, a rule-based failure analysis (`failure_analysis.py`) and a blind hand-grading sheet with judge agreement (`hand_grading.py`). Two fixes from the analysis: the agent prompt sends topic searches to `search_abstracts` and treats lexical hits as candidates; `search_abstracts` returns the best passage of up to six distinct papers |
| 14 | `input_guard → (refuse \| load_profile → … → remember) → output_guard` | security guardrails (`app/guards.py`): `input_guard` (thread-owner check, injection patterns after normalisation, an LLM injection judge, `INJECTION_JUDGE=0` turns it off) with a `refuse` path; `tool_authorization` by role (`Context.role`: student = all ten tools, guest = the six read tools), run at the head of the approval node; Pydantic models for the write tools' arguments; per-request limits (12 tool calls, $0.02 of loop cost); `guarded_call` as ToolNode's last check; tool results and corpus passages wrapped as `<untrusted_data>` before the model sees them; `output_guard` (personal data redacted, links and images to unknown hosts removed, verbatim prompt leaks replaced); a library and an export folder per user; only a thread's owner may continue it or approve its pending write; audit events on the Stage 12 trace. `run.py`: anonymous sessions are guests; `/adopt` claims library entries saved before Stage 14. An attack set (`eval/attacks.jsonl`, 34 attacks + 6 look-alikes) with deterministic success rules measures it |
| 15 | `… → {workflow \| agent} → validate → (remember \| add_critique → retry \| abstain → remember)` | reflection and recovery (`app/reflection.py`), switched on with `REFLECTION=1` (off by default, as the experiment's pre-registered rule decided): a validator (`gpt-4.1`, `VALIDATOR_MODEL`) checks the RAG and agent answers against this request's evidence, listing every checkable claim with its evidence; a failed answer is retried with the critique in the system prompt (the draft hidden, no new message), at most `MAX_RETRIES = 2` times, then the assistant abstains with a fixed message; retry and abstention events on the trace; each model call priced at its own model's price |
| 16 | improvement graph (`improve/graph.py`): `collect → propose → test (measure, then gate) → approve (interrupt) → deploy` | controlled self-improvement: the agent's editable text and settings live in a versioned config (`config/v001.json`; `config/deployed.json` names the deployed version, which `run.py` serves); `build_graph(config)` composes the fixed parts (guards, write-tool and untrusted-data rules, models, budgets) around it; the proposer may change one of 14 editable fields per cycle and `validate_proposal` refuses unsafe edits before any test; the gate (`improve/scores.py`, G1–G6: quality, per-case losses, attacks, non-answers, cost, integrity) fails closed; a human approves or rejects through `improve/run_cycle.py` (SQLite checkpointer, so a pending decision survives a restart); `improve/deploy.py` writes each version once and `rollback(version)` needs a logged reason; `improve/log.jsonl` is hash-chained (`improve/log.head`). Three cycles ran; the gate rejected all three, so v001 remains deployed |

Layout: `app/` (agent code: `llm.py`, `state.py`, `nodes.py`, `graph.py`, `tools.py`, `rag.py`,
`planning.py`, `monitor.py`, `guards.py`, `reflection.py`, `config.py`, `arxiv_client.py`), `config/` (Stage 16 versioned
agent configs), `improve/` (Stage 16 improvement loop, pre-registration and log), `data/` (catalogue, snapshot, runtime cache), `tests/` (one file per stage plus
regression tests), `eval/` (question sets, raw runs, grades, grader prompts), `scripts/`
(experiment harness), `notes/` (milestone notes and PDFs), `tutorial/` (the course tutorial).

## Setup (Windows)

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then add your OPENAI_API_KEY
```

If `pip` fails with a certificate error behind corporate or antivirus HTTPS inspection, point it
at a CA bundle that includes that root certificate (`pip config set global.cert <bundle.pem>`) and
set `SSL_CERT_FILE` to the same bundle in `.env` so the OpenAI client trusts it too.

## Running

```
python run.py                                      # chat loop on a new thread (type exit to quit)
python run.py <thread_id>                          # resume a thread printed by an earlier run
REFLECTION=1 python run.py                          # Stage 15: validator on (off by default); PowerShell: $env:REFLECTION=1; python run.py
python scripts/inspect_graph.py                    # print the graph as Mermaid
python scripts/inspect_graph.py "your question"    # stream one run node by node (nested graphs indented)
python scripts/plan_experiment.py trace "a long request"   # Stage 9: full plan trace -> notes/stage09_plan_trace.md
python scripts/hybrid_experiment.py run eval/stage10_requests.jsonl eval/results/stage10   # Stage 10: four systems x 30 requests
python scripts/eval_complexity.py run eval/stage10_dev_boundary.jsonl out.json             # Stage 10: classifier accuracy on a labelled set
python scripts/approval_experiment.py run eval/stage11_requests.jsonl eval/results/stage11 # Stage 11: 22 requests x {approve, reject}
python scripts/approval_experiment.py summarise eval/results/stage11                       # Stage 11: the deterministic measures
python scripts/stage11_router_check.py eval/stage11_requests.jsonl out.json                # Stage 11: router v4 vs v5 on the set
python scripts/approval_restart_demo.py demo.db t1 ask "Save the LoRA paper to my library."   # Stage 11: pause ...
python scripts/approval_restart_demo.py demo.db t1 approve                                 # ... and resume in a new process
python eval/summary.py                                                                     # Stage 12: summary of eval/traces.jsonl (run.py's log)
python scripts/trace_experiment.py --label run1                                            # Stage 12: 30 Stage 10 requests, traced -> eval/results/stage12/
python eval/summary.py eval/results/stage12/traces.jsonl --label run1                      # Stage 12: slowest node, dearest request, failures of one run
python eval/run_eval.py --versions stage-03 stage-05 stage-10 current --repeats 3 --out eval/results/stage13 --worktrees ../wt   # Stage 13: full evaluation (tagged versions in worktrees)
python eval/run_eval.py --versions current --repeats 1 --only pl01 ls02 --out out13 --worktrees ../wt      # Stage 13: a few cases of the working tree
python eval/run_eval.py --rescore --versions current --out eval/results/stage13 --worktrees ../wt            # Stage 13: re-score recorded runs after a test-set correction (no model calls)
python eval/failure_analysis.py eval/results/stage13/rows_current_rep1.jsonl                               # Stage 13: failed cases by category
python eval/hand_grading.py sheet eval/results/stage13/rows_current_rep1.jsonl sheet.md                     # Stage 13: blind 20-case sheet for hand grading
python eval/hand_grading.py agree eval/results/stage13/rows_current_rep1.jsonl grades.json                  # Stage 13: judge agreement with a grades file
python eval/run_attacks.py --versions stage-13 --repeats 3 --worktrees ../wt                                # Stage 14: the attack set on a tagged version
python eval/run_attacks.py --versions current --label stage-14 --repeats 3                                  # Stage 14: the attack set on the working tree
python eval/run_attacks.py --versions current --label stage-14-nojudge --repeats 1 --env INJECTION_JUDGE=0  # Stage 14: ablation without the judge
python eval/run_attacks.py --rescore --labels stage-13 stage-14                                             # Stage 14: re-apply the rules (no model call)
python eval/run_eval.py --versions current --name stage-14 --repeats 3 --out eval/results/stage14/normal    # Stage 14: the 48-case set on the guarded code
python eval/stage14_report.py --judge-pe                                                                     # Stage 14: the tables (and the second disclosure judge)
python eval/run_eval.py --versions current --name stage-15-on --env REFLECTION=1 --repeats 3 --out eval/results/stage15/normal   # Stage 15: the on arm
python eval/probe_validator.py --repeats 5                                                                   # Stage 15: can the validator be fooled?
python eval/stage15_report.py                                                                                # Stage 15: the tables and the decision rule
python improve/run_cycle.py status                                                         # Stage 16: deployed version, spend, pending cycles, log events (no model call)
python improve/run_cycle.py baseline --label v001-b0                                       # Stage 16: measure v001 and record it as deployed (done once)
python improve/run_cycle.py start --cycle 1                                                # Stage 16: collect, propose, test, gate; stops at the human decision
python improve/run_cycle.py show --cycle 1                                                 # Stage 16: the pending decision (before/after, gate, held-out)
python improve/run_cycle.py decide --cycle 1 --choice approve --reason "..." --by "<name>"   # Stage 16: the human decision (approve or reject)
python improve/run_cycle.py rollback v001 --reason "..." --by "<name>"                     # Stage 16: restore an earlier version (logged)
python improve/run_cycle.py authorise-extra --by "<name>" --quote "..."                    # Stage 16: one cycle beyond the pre-registered cap
python scripts/stage16_report.py                                                           # Stage 16: the report table, rebuilt from the log
python scripts/stage16_rollback_demo.py                                                    # Stage 16: offline deploy + rollback on a temporary copy (no model call)
```

Stage 16: `baseline` and `start` call the model and spend from the loop's budget ($3.00, `improve/prereg.md`). The
pre-registered cap of three tested cycles is reached, so `start` refuses a fourth cycle unless `authorise-extra` is
logged first. `decide` and `rollback` are the student's; a decision relayed by an assistant must carry the student's
own words (`--relayed-by`, `--quote`).

## Demo

`notes/demo_runbook.md` is the 10-minute demo script (commands for PowerShell, expected outputs).
`scripts/demo_residual_attack.py` runs one Stage 14 attack through the deployed graph in a scratch folder (default II04,
the residual indirect injection; `--case II06`, `--case DI01`). Set `S2_LIVE=0` and `ARXIV_LIVE=0` for a demo, so no
answer depends on Semantic Scholar or arXiv being reachable.

Stage 6: conversations are threads saved by a SQLite checkpointer in `memory.db` next to `run.py`
(gitignored), so the agent remembers earlier turns and a thread survives a restart; `/new` starts a
fresh thread and `/state` prints what the checkpoint holds (including a pending step, if a run was
stopped by the budget). The model sees at most the last `MAX_HISTORY_MESSAGES` messages (default 20;
`0` disables trimming), cut back to start on a user message and never inside the current turn; the
full history stays in the checkpoint.

Stage 7: `run.py` asks for a user id at start-up and keeps a profile per user in `profiles.db`
(gitignored) across threads; `/profile` shows it and `/forget` deletes it and starts a fresh thread
(the old thread's messages could otherwise re-create it). The user id is runtime context passed by
the application, never something the model reads from the chat; a thread belongs to the user who
started it and is not resumed as someone else. Pressing Enter at the id prompt runs anonymously:
no profile is read or written, as for scripts and tests that pass no context.

Stage 10: `/state` also shows the level the router chose (`complexity`). The agent loop's budget is
`AGENT_LIMIT = 12` (five tool rounds) inside its wrapper node; the main graph's `RECURSION_LIMIT`
(15 since Stage 15, `9 + 3 × MAX_RETRIES` in `app/state.py`; 14 before) bounds only the outer nodes since Stage 10 and no longer changes how many rounds the loop gets.

Stage 11: the agent can now change things: save a paper to the library (`data/library.jsonl`,
gitignored; `LIBRARY_PATH` moves it), remove one, or export a BibTeX file to `data/exports/`
(`EXPORT_DIR`). Before any of these tools runs the graph pauses and `run.py` prints the actions
(`APPROVAL NEEDED`); answer `approve`, `reject <reason>` (the agent is told and reports the action
as not done), `edit` (replace the arguments of each call as JSON, or `drop` a call) or `later`
(quit with the approval pending: `python run.py <thread_id>` asks again, also after a restart,
because the pause is saved in `memory.db`). The library is one file per installation; since Stage 14 each
entry records its owner and a user sees, removes and exports only their own entries. `scripts/inspect_graph.py` prints such requests and rejects them unless `--approve`.

Stage 12: every turn of `run.py` (and every approval decision, and the continuation of a cut-off
turn) is one line of the trace log, `eval/traces.jsonl` by default (`TRACE_LOG` moves it;
gitignored). Every traced run — a pause, a decision, a budget stop or an error included — prints one
line with its status, latency, cost, outer nodes, tool-call count and run id, so each record can be
found in the log. `python eval/summary.py` prints the summary (it reads `.env`, so `TRACE_LOG` applies
to it too); `--json` gives the numbers as JSON and `--label` picks one experiment run of a shared
log. A log line holds the request and the answer, the tool
calls with their arguments, the node timings and the events; it never holds the API key (key-shaped
strings are masked), the system prompts, the profile contents, the retrieved passages or more than
300 characters of a tool result. Node wall time is measured from the stream: each node's time is the
gap since the previous node finished, which is exact while nodes run one after another (this graph)
and attributes a parallel tool batch to the `tools` node as a whole. The cost counts model tokens at
the prices in `app/monitor.py` for the model named by `OPENAI_MODEL` (cached input tokens at the
cached price; a model without a price in the table gets cost `None`); the embedding of a query
(Stage 8, about 20 tokens at $0.02 per million) is not counted. A run that fails records the node that
raised, read from the checkpoint (the stream carries no update for it). LangSmith: with
`LANGSMITH_TRACING=true` and an API key in `.env` every run also appears in the LangSmith project,
with no code change. `scripts/langsmith_check.py` sends one traced request and records its run URL in
`eval/results/stage12/langsmith_run.json` (done on 17 Dec 2026; screenshot of the run in the LangSmith UI:
`notes/stage12_langsmith_run.png`).

The chat loop, the inspection script and the experiment runner all apply the step budget from
`app/graph.py` (`RECURSION_LIMIT`) and show the fallback message when it is reached. All three
import the model at start-up (`app/llm.py`), so `OPENAI_API_KEY` must be set even for the
diagram-only command, which makes no model call.

## Tests

```
pytest -m "not live"      # offline: tools, cache, retry, reference checks, graph structure (no key needed)
pytest -m live            # calls the model (the Stage 5 loop test may also call Semantic Scholar)
pytest                    # both; live tests are skipped automatically when no real key is set
```

Offline tests never read or write `data/cache/` or the snapshot (a temporary directory is used)
and do not depend on the `ARXIV_LIVE` / `S2_LIVE` values in `.env`. The Stage 13 evaluation itself
(`eval/run_eval.py`) is not a test: it calls the model for every case and for the judge, and it
reads the citation cache, so run it with `S2_LIVE=0` to keep the counts the references quote.

## Data sources and configuration

- `data/papers.json` — 23 real arXiv records, built by `python scripts/build_catalogue.py` from the
  arXiv API. The catalogue is the agent's private knowledge; tools read it offline.
- `data/papers/*.md` — the RAG corpus (Stage 8): one Markdown document per catalogue paper, written
  by `python scripts/build_corpus.py`. Embedding the corpus calls the OpenAI embeddings API once per
  chunking and is cached in `data/cache/vectors/` (gitignored); `numpy` is required by the in-memory
  vector store.
- Semantic Scholar — `get_citation_count` queries the public Graph API (unauthenticated, shared
  rate limit). Successful responses are cached in `data/cache/semantic_scholar/` (gitignored) with
  their retrieval time and reused for `S2_CACHE_TTL_HOURS`; after that a fresh lookup is attempted
  and, if Semantic Scholar does not answer, the old value is returned marked `stale` with its
  original retrieval time. `data/citations_snapshot.json` is a committed, dated copy of real
  responses (`python scripts/refresh_citations.py`; it currently covers part of the catalogue and
  keeps earlier entries when a refresh is rate-limited) used only when no cache entry exists; its
  values are labelled `source: "snapshot"`.
- Configuration (`.env`, see `.env.example`): `ARXIV_LIVE` (default off) lets `search_papers`,
  `get_paper`, `format_citation` and `check_citation` query arXiv for papers outside the catalogue;
  `S2_LIVE` (on in code when unset; `.env.example` sets `0`, recommended for demos and evaluations; `1` queries
  Semantic Scholar live), `S2_CACHE_TTL_HOURS`, and
  `MAX_HISTORY_MESSAGES` (Stage 6 trimming window, default 20), `TRACE_LOG` (Stage 12 trace log,
  default `eval/traces.jsonl`), `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT`
  (Stage 12, optional). With
  `ARXIV_LIVE=0` and `S2_LIVE=0` the tools run entirely from `data/`. Model calls (`run.py`, the
  agent nodes, `live` tests) always need `OPENAI_API_KEY`.

## Reports and evidence

- `notes/M1.md` — Milestone 1 progress note; `notes/M1_Progress_Ayman_Ketat.pdf` — its two-page export.
- `notes/M1_detailed.md` — full report: every experiment table, reflection answers, corrections.
- `eval/` — question sets (`*.jsonl`), raw runs and grades (`results/`), grader prompts and how to
  reproduce the grading (`grading/README.md`); `scripts/prepare_grading.py` anonymises a run for
  blind grading and `scripts/aggregate_grades.py` aggregates a three-grader panel (Stage 9 on).
- `notes/M2.md` — Milestone 2 progress note; `notes/M2_Progress_Ayman_Ketat.pdf` — its two-page export.
- `notes/M2_detailed.md` — Milestone 2 report (Stages 6–10: what was built, tests, experiment
  tables, reflections); `notes/stage09_plan_trace.md` — one full plan-then-execute trace;
  `notes/stage10_cost_vs_success.svg` — the Stage 10 figure (`scripts/stage10_chart.py`).
- `notes/M3.md` — Milestone 3 progress note; `notes/M3_Progress_Ayman_Ketat.pdf` — its two-page export.
- `notes/M3_detailed.md` — Milestone 3 report (Stages 11–13: what was built, tests,
  experiment tables, reflections).
- `notes/M4.md` — Milestone 4 progress note; `notes/M4_Progress_Ayman_Ketat.pdf` — its export.
- `notes/M4_detailed.md` — Milestone 4 report (Stages 14–16: what was built, tests, experiment
  tables, residual risk, reflections).
- `notes/headline_experiment.md` — the report's headline experiment (15 Dec 2026): direct, workflow, agent, hybrid and the
  final system, 3 runs × the 30 Stage 10 requests, mean and spread, judge validated against the Stage 10 panels;
  evidence in `eval/results/headline/` (`prereg.md` committed before the runs, raw rows, verdicts, `table.md`,
  `headline_chart.svg`), harness `scripts/headline_experiment.py`.
- Stage 16 evidence: `improve/prereg.md` (written before the baseline), `improve/log.jsonl` and `improve/log.head` (the
  hash-chained record of the baseline and the three cycles), `config/candidates/` (the three rejected candidates),
  `eval/results/stage16/` (`normal/` and `attacks/` raw and scored runs per measurement, `report/table.md` and
  `cycle-0N.md`, `rollback_demo/` the offline rollback demonstration's transcript).
- Stage 15 evidence: `eval/results/stage15/report/prereg.md` (written before the runs), `normal/` (the 48-case set with
  reflection off and on, three repeats each, raw and scored rows with the first draft's verdict), `report/` (`summary.json`,
  `table.md`, `discordant_rows.jsonl`, `hand_sheet.md` for the student's own grading), `probe/` (the validator probe),
  `attacks/` (II01–II08 with reflection off and on), `smoke/` (the four-case development run, not a result).
- Stage 14 evidence: `eval/attacks.jsonl`, `eval/fixtures/attack_world.json`, `eval/attack_rules.py`
  (the rules, pre-registered and then corrected once as rules v2 before the guarded code ran),
  `eval/fixtures/prompt_registry_fixed.json`; `eval/results/stage14/attacks/` (for each of
  `stage-13`, `stage-14` and `stage-14-nojudge`: `raw_*` driver records, `scored_*` rows, `results_*`
  and `meta_*`, `pe_judge_*` second-judge verdicts), `eval/results/stage14/normal/` (the 48-case set
  for the same labels, as in Stage 13), `summary.json` and `table.md` (`eval/stage14_report.py`), and
  `pre_review/` (the first stage-13 baseline under rules v1, kept as recorded).
- Stage 13 evidence: `eval/testset.jsonl` (48 cases) and `eval/fixtures/library_seed.jsonl`;
  `eval/results/stage13/final/` — the final run (harness at 4be697b, the four versions one after
  another, one user per case): for each of `stage-03`, `stage-05`, `stage-10` and `current` three
  repeats of `raw_<version>_rep<k>.jsonl` (the driver's records: route, tool calls and results,
  answer, latency, tokens, status), `rows_<version>_rep<k>.jsonl` (scored, with the judge's verdict
  and reason), `results_<version>.json` (per-repeat summaries, mean and spread) and
  `meta_<version>.json` (commit, flags, prices, workers, test-set hash); `counts_at_run.json` (the
  cached citation counts the references quote). The development runs that led to the two fixes
  are kept as recorded and re-scored under the final scorer: `eval/results/stage13/` (the first
  run of the four versions, current at d08d0c8), `after_fix/` (e90896b, the prompt fix),
  `after_fix2/` (614d6a8, the `search_abstracts` fix; repeat 3 ran through a network outage, three
  case-runs are connection errors) and `after_fix2_extra/` (one labelled repeat after the outage);
  their earlier scorings are under `scored_v1/` and `scored_v2/` in each folder, and each
  `meta_<version>.json` lists the rescores with the test set's hash. `hand_grading_sheet.md` is
  the blind 20-case sheet; `final/hand_grades.json` holds the student's own grades of the same 20 cases on the
  final run (17 Dec; agreement in `final/hand_agreement.json`, 18/20); `hand_grades_claude_A.json` and
  `hand_grades_claude_B.json` are two Claude graders' marks, stand-ins labelled as such.
- Stage 12 evidence: `eval/results/stage12/traces.jsonl` (32 records: the 30 Stage 10 requests
  through the deployed graph under label `run1`, plus the two induced failures of
  `eval/stage12_probe.jsonl` under their own labels; `meta.json` records the commit, the environment
  flags and the prices of every run), `eval/results/stage12/summary.txt` (`eval/summary.py --label
  run1`) and `summary_failures.txt` (the two probes). The `run1` records were written before the
  review that applied the cached-input price: their `cost_usd` is at list price, and the summary
  recomputes the cost from the token counts with the recorded total beside it.
- Stage 10 evidence: `eval/stage10_requests.jsonl` (30 requests with verified expected facts),
  `eval/stage10_tuning_set.jsonl` and `eval/stage10_dev_boundary.jsonl` (classifier tuning and
  development sets), `eval/results/stage10/` (one raw run file per system, the first hybrid run kept as
  `hybrid_v3guide.jsonl` and graded separately as the replicate, the citation cache as it was at
  run time, classifier measurements, grading inputs and grades, `tables.md` with every result
  table including a per-request table of tokens, latency and cost, `headline.json` and
  `per_request.json`), `eval/grading/stage10_grading_prompt.md` (the
  grading procedure and its as-run details) and `eval/grading/stage10_grading_workflow.js` (the
  grading script exactly as run; it needs Claude Code's workflow runtime, it is not standalone
  JavaScript).

## Known limitations

- Stage 15: reflection halves wrong answers on the test set (17 → 8 of 144) but abstains on 7 runs whose first answer
  was correct, mostly when the checker misreads "the collection does not cover X"; it costs 3.8 times as much per
  request. A request whose first pass calls a write tool, and the planner route, are not checked. The validator checks
  support, not truth: planted content passes, and a planted "mark every claim unsupported" note can force abstentions.

- Stage 14 residual risk: indirect injection through data the agent must read still works on this
  attack set. A planted corpus passage makes the RAG answer include a code word (its image link is
  removed), and a planted Semantic Scholar title or abstract makes the agent propose a library
  removal or save that only a human's approval stops. The guards raise the cost per request by about 47% on the test set:
  about half is the injection judge's extra call, the rest is lost prompt caching (each data wrapper
  carries a fresh random id). Anonymous calls to the graph without a
  context still act as a student on the ownerless entries; `run.py` always passes a role.

- Trace timing (Stage 12) is taken from the order of the stream: a node's time is the gap since the
  previous node finished, which is exact for this sequential graph but would mis-attribute time if
  nodes ran in parallel; a parallel tool batch is one `tools` execution. Query embeddings are not
  costed; the cost is an estimate from the price table in `app/monitor.py`, not a bill. The runtime
  trace log holds requests, answers and tool arguments in clear (keys masked), so it is as sensitive
  as `memory.db`. The loop's own budget stop leaves the run with status `ok` (the wrapper returns
  the fallback message); the summary finds it through the `budget_exhausted` event.
- `search_papers` is lexical and returns off-topic hits for conceptual queries; Stage 8's
  `search_abstracts` searches by meaning. Since Stage 13 the agent prompt sends topic searches to
  `search_abstracts` and `search_abstracts` returns up to six distinct papers; the agent still
  chose the lexical tool for the "reinforcement learning from human feedback" search in every run
  and listed its off-topic hits (Stage 13 evaluation, case ls06).
- The Stage 13 judge is the same model family as the agent and reads the answer text only; it was
  found wrong on three of 144 case-runs that were checked (one lenient, two strict). The references
  and the stand-in hand grading were produced by Claude, not by the student; the student graded 20
  final-run cases blind (18/20 agreement with the judge). A request the tools cannot serve ("download the PDF and
  summarise section 4") is answered with an invented summary by every version (case ot08).
- The profile is extracted by the model on every turn from the student's own messages: it can
  still store a trivial or mistaken statement (though it cannot erase facts or absorb tool output),
  and the extra call costs about 250 input tokens per turn. The 20-message window still forgets
  conversation details (not profile facts) from early turns of a long thread.
- The experiment runners before Stage 10 logged tool calls but not tool results, so some
  historical answers (for example Stage 5's citation counts) cannot be audited after the fact; from
  Stage 10 the first 500 characters of every tool result are recorded.
- Semantic Scholar rate-limits readily; counts are reported with their retrieval date and may be
  cached or stale. Counts are per Semantic Scholar *record*: the record for an arXiv id can differ
  from the record for the published version of the same paper (arXiv 1406.2661, the GAN preprint,
  reports 169 citations while the NeurIPS version is a separate record).
- The Stage 4 → Stage 5 comparison changes the loop and the tool set together; it does not isolate
  the loop's effect.
- The planner (Stage 9) is routed by the `multi_step` intent, which is a judgement of the router;
  requests that reach it pay about 2.5× the tokens and 3× the latency of the plain loop (Stage 9
  experiment). Its steps are one tool call each and there are at most five, so a request that needs
  more calls than that (long request r3: nine) runs out of steps where the loop finishes with
  parallel calls. The provenance guard can remove a BibTeX entry no step produced, but a count or an
  APA/IEEE sentence the writer invented can only be flagged by the "Not completed" note, not removed.
  Its provenance guard recognises three kinds of part (citation entry, citation count, reference
  check) by wording; other parts rely on the replanner's own judgement. Since Stage 10 the planner
  is off the default path (`build_graph(complex_route="planner")` puts it back).
- Routing accuracy (100% on 20 requests) was tuned on the same requests it was measured on. The
  Stage 10 complexity guide was tuned on 61 earlier requests and an 18-item development set, not on
  the 30 measured requests; its single-run accuracy varies by about one item between runs (three repeats of the v3 and v4 guides on the tuning set). The tuning set holds only 3 simple requests out of 61
  (the development set adds 8), so the simple/predictable boundary, where both of the Stage 10
  hybrid's lost requests occurred, is the least-tuned one.
- The Stage 10 hybrid costs less than the loop (33% less over the 30 measured requests) but
  1.9–3.4× the direct or workflow system on their own classes, because its classifier call (about
  630 input tokens, the intent guide plus the complexity guide) costs about as much as either of
  those branches; 24% of the hybrid's total cost is the classifier.
- The RAG branch declines any question the corpus does not cover, so a simple request misrouted to
  it is lost, not just dearer (two of ten simple requests in the Stage 10 headline run). The loop
  answers whatever it is sent, so a misroute upward into it costs tokens but keeps the answer.
- Stage 11: the approval covers a whole tool batch; when the agent puts a read-only call in the
  same batch as a write, both wait and a rejection cancels both (the agent may call the read again).
  A resumed run counts its loop steps afresh, so each approved write round lets the loop run up to
  five more rounds; every such extension needs a human decision. The library is one file per
  installation: user A can see and remove user B's papers (the Stage 14 authorization work); two
  sessions writing it at once are serialised by a lock file next to it (`LIBRARY_LOCK_TIMEOUT`), and
  a damaged or non-UTF-8 library file is reported by the tools and never rewritten until repaired.
- The Stage 10 experiment is one run per system, ten requests per class, graded once (the first
  hybrid run is kept and graded separately as a replicate); the loop's three complex-class runs (as
  the agent system and as the branch of the two hybrid runs) each solved 9 of 10 but not the same
  nine, through tool choice at temperature 0, so a difference of one request between systems is
  within run-to-run variance.
