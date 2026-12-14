# mai580-agent — Research Assistant

MAI 580 course project (Use Case B). A LangGraph agent that answers questions about
machine-learning papers: it finds papers in a local catalogue, returns records and citations,
checks references a student quotes, and reports Semantic Scholar citation counts. The agent is
grown stage by stage following the course tutorial; **Stages 1–9 are complete** (tags `stage-01`
to `stage-09`). Stages 10–16 are not started: `app/guards.py`, `app/monitor.py` and
`app/reflection.py` are empty placeholders for them.

## What is implemented (Stages 1–9)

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

Layout: `app/` (agent code: `llm.py`, `state.py`, `nodes.py`, `graph.py`, `tools.py`, `rag.py`,
`planning.py`, `arxiv_client.py`), `data/` (catalogue, snapshot, runtime cache), `tests/` (one file per stage plus
regression tests), `eval/` (question sets, raw runs, grades, grader prompts), `scripts/`
(experiment harness), `notes/` (milestone notes and PDF), `tutorial/` (the course tutorial).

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
python scripts/inspect_graph.py                    # print the graph as Mermaid
python scripts/inspect_graph.py "your question"    # stream one run node by node (nested graphs indented)
python scripts/plan_experiment.py trace "a long request"   # Stage 9: full plan trace -> notes/stage09_plan_trace.md
```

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
no profile is read or written, as for scripts and tests that pass no context. The step budget is
14 since Stage 7 (two steps for the memory nodes plus up to four tool rounds).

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
and do not depend on the `ARXIV_LIVE` / `S2_LIVE` values in `.env`.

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
  `S2_LIVE` (default **on**; set `0` to turn Semantic Scholar off), `S2_CACHE_TTL_HOURS`, and
  `MAX_HISTORY_MESSAGES` (Stage 6 trimming window, default 20). With
  `ARXIV_LIVE=0` and `S2_LIVE=0` the tools run entirely from `data/`. Model calls (`run.py`, the
  agent nodes, `live` tests) always need `OPENAI_API_KEY`.

## Reports and evidence

- `notes/M1.md` — Milestone 1 progress note; `notes/M1_Progress_Ayman_Ketat.pdf` — its two-page export.
- `notes/M1_detailed.md` — full report: every experiment table, reflection answers, corrections.
- `eval/` — question sets (`*.jsonl`), raw runs and grades (`results/`), grader prompts and how to
  reproduce the grading (`grading/README.md`); `scripts/prepare_grading.py` anonymises a run for
  blind grading and `scripts/aggregate_grades.py` aggregates a three-grader panel (Stage 9 on).
- `notes/M2_detailed.md` — Milestone 2 report so far (Stages 6–9: what was built, tests, experiment
  tables, reflections); `notes/stage09_plan_trace.md` — one full plan-then-execute trace.

## Known limitations

- `search_papers` is lexical and returns off-topic hits for conceptual queries; Stage 8's `search_abstracts` searches by meaning, but the agent prefers the lexical tool unless prompted (Stage 8 experiment).
- The profile is extracted by the model on every turn from the student's own messages: it can
  still store a trivial or mistaken statement (though it cannot erase facts or absorb tool output),
  and the extra call costs about 250 input tokens per turn. The 20-message window still forgets
  conversation details (not profile facts) from early turns of a long thread.
- The experiment runner logs tool calls but not tool results, so some historical answers (for
  example citation counts) cannot be audited after the fact (Stage 12 adds run logging).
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
  check) by wording; other parts rely on the replanner's own judgement. Stage 10 adds a complexity
  router so that each request goes to the cheapest architecture that solves it.
- Routing accuracy (100% on 20 requests) was tuned on the same requests it was measured on.
