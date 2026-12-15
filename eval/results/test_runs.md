# Test runs

Historical runs: each tag was checked out into a temporary `git worktree`, the local `.env` copied
in, and `python -m pytest -q` run with the project venv. The `stage-01` to `stage-05` rows were run on
2026-10-24; the `stage-06` to `stage-09` rows were added on 2026-12-14, as those stages were
committed and tagged (2026-12-13/14; header corrected 2026-12-15). Tool tests (Stage 4–5) need no network; the other
tests call `gpt-4.1-mini`. Today's re-run of every tag is at the end of this file.

| tag | commit | test files | result |
|---|---|---|---|
| stage-01 | 51d3e3a | test_stage01 (2 tests: graph has a `model` node; one invoke → 2 messages) | 2 passed |
| stage-02 | 1ab6b55 | test_stage01 (1), test_stage02 (1) | 2 passed |
| stage-03 | 16f77b2 | test_stage01 (1), test_stage02 (1), test_stage03 (2, parametrized) | 4 passed |
| stage-04 | ee29083 | + test_stage04 (3, offline tool tests) | 7 passed |
| stage-05 | e996a70 | + test_stage05 (8: loop, structure, 5 check_citation cases, stubbed count) | 15 passed |
| stage-06 | d702f21 | + test_stage05_regressions (50, offline) + test_stage06 (trimming, budget repair, 2 live) | 75 passed (68 offline + 7 live) |
| stage-07 | 7457c14 | + test_stage07 (store wiring, profile merge, extractor guard, 2 live) | 86 passed (77 offline + 9 live) |
| stage-08 | tag `stage-08` | + test_stage08 (chunking, cache, nodes, wiring, 2 live) | 99 passed (88 offline + 11 live) |
| stage-09 | b2d8326 | + test_stage09 (planner, executor, replanner, provenance guard, 2 live) | 179 passed (166 offline + 13 live) |

Why the Stage 1 count drops from 2 to 1: `test_graph_compiles` asserted `"model" in graph.get_graph().nodes`;
Stage 2 replaced that node with `analyze → generate → review`, so the test was removed and only the
input/output contract (`test_single_node_answers`) was kept. `test_stage02` was later pointed at
`build_workflow()` when Stage 3 changed the entry point.

Working tree at stage-05 (2026-10-24): `python -m pytest -q` → 15 passed.
Current working tree (2026-12-14, Stage 8): `pytest -m "not live"` → 88 passed; `pytest -m live` → 11 passed.
Current working tree (2026-12-14, Stage 9): `pytest -m "not live"` → 166 passed; `pytest -m live` → 13 passed.

## Stage 10: tests rewritten for the new wiring (2026-12-14)

Stage 10 replaced the Stage 3 intent router by the complexity router and turned the architectures
into compiled subgraphs, so four structural tests asserted edges that no longer exist in the main
graph. Each was rewritten to assert the same property where it now lives; no test was deleted.

| test | before | after | reason |
|---|---|---|---|
| `test_stage05::test_graph_closes_the_loop` | `("tools","agent")` edge in `build_graph()` | the same edge in `build_agent_graph()`; `agent` node present in the main graph | the loop is its own compiled graph run inside the `agent` node, so the main graph shows one node |
| `test_stage07::test_graph_wiring_for_memory` | `classify`, `grounded_answer`, `answer_general` → `remember`; `build_graph(rag="none")` | `classify_complexity`; `direct_answer`, `workflow`, `agent` (and `plan_execute` with `complex_route="planner"`) → `remember` | the memory contract (profile first, every answer through `remember`) is unchanged; the nodes around it are the three architectures |
| `test_stage08::test_wiring_routes_concept_by_rag_mode` | `build_graph(rag=mode)` edges for three modes | the `predictable` edge to `workflow`; `retrieve → grounded_answer` on `build_rag_graph()`; the three `build_rag_variant` kinds still build | the `rag=` knob was removed: the Stage 8 experiment settled that explanations go to workflow RAG; the variants stay for the Stage 8 experiment |
| `test_stage09::test_main_graph_routes_multi_step_to_plan_execute` | `("classify","plan_execute","multi_step")` | `("classify_complexity","plan_execute","complex")` with `complex_route="planner"`; the default routes complex to `agent` | the planner is no longer reached by an intent; Stage 9's data keeps it off the default path |

New: `tests/test_stage10.py` (router fallbacks and one-call contract, hybrid wiring and versions,
subgraph checkpointing, agent budget five rounds / sixth stopped, raw-node semantics, offline
end-to-end run with a budget stop, subgraphs write back once; 1 live test, 3 parametrized cases).

Current working tree (2026-12-14, Stage 10, before the experiment run): `pytest -m "not live"` → 177 passed; `pytest -m live` → 16 passed.
After the experiment run, the grading and the report (2026-12-14; `app/` as at `6e0a27a` = `5dbfc29` plus the v4 complexity guide, scripts added): `pytest -m "not live"` → 177 passed; `pytest -m live` → 16 passed.
After the Stage 10 review fixes (2026-12-14, the commit tagged `stage-10`: subgraph output schema, error-payload filter in the budget note, budget detection in the scripts, two new offline tests and two extended ones): `pytest -m "not live"` → 179 passed; `pytest -m live` → 16 passed.

## Stage 11 (human oversight)

Two earlier tests pinned a contract Stage 11 reverses, and were rewritten rather than deleted:

| test | pinned before | pinned now | why |
|---|---|---|---|
| `test_stage09::test_inner_graphs_do_not_checkpoint` → `test_inner_graphs_inherit_the_checkpointer` | `build_react_graph().checkpointer is False`, idem the planner graph | both `is None` (inherit the main graph's saver) | a pause at the approval node can only be resumed from the loop's own saved state; with `False` the agent node runs again on resume (`test_stage11::test_without_the_checkpointer_the_agent_would_run_again_on_resume`) |
| `test_stage10::test_subgraphs_never_checkpoint` → `test_subgraph_checkpointing_contract` | direct, RAG and agent graphs all `False` | direct and RAG `False`; the agent loop `None` | same reason; the direct and RAG subgraphs have no approval node |

New: `tests/test_stage11.py` (write-tool registry and docstring convention, routing after the agent,
the approval request and the edit validation, pause / approve / reject / edit / invalid decision, mixed
batches, the node re-runs on resume while the agent does not, why `checkpointer=False` would be unsafe,
a new question during a pause, a resume with nothing pending, the budget counter after an approval,
a pending approval across two SQLite savers, experiment versions without a checkpointer, the deployed
graph with a stubbed router and model, the planner path, the library tools; 1 live test = the
tutorial's).

Working tree on 2026-12-14 after the design review and before the experiment run: `pytest -m "not live"` → 210 passed (17 deselected); `pytest -m live` → 17 passed. After the adversarial review's fixes (eight regression tests added, one rewritten so its no-context half can fail): `pytest -m "not live"` → 218 passed; `pytest -m live` → 17 passed. The tutorial's live test failed 1 of 2 runs before the "never ask for confirmation" sentence was added to `AGENT_PROMPT` (the model asked in text instead of calling the tool) and passed 2 of 2 after it.

## Stage 12 (monitoring)

No earlier test changed. New: `tests/test_stage12.py` (emit() outside a run, the trace record of a
wrapped loop with a tool event, model-call attribution to the node that made it through a fake chat
model and through the callback handler directly, tool errors returned vs raised, the four statuses,
a pause and its resume as two runs, key-shaped strings masked in the log, the project's step budget as
the default, the deployed graph with the Stage 10/11 stubs, the summary numbers, the eval/summary.py
command; 1 live test = the tutorial's `test_trace_written` with a use-case-B question).

Working tree on 2026-12-14 before the experiment run: `pytest -m "not live"` → 232 passed (18
deselected); `pytest -m live tests/test_stage12.py` → 1 passed. After the experiment and the summary
changes (commit ed67528): `pytest -m "not live"` → 232 passed; `pytest -m live` → 18 passed (89 s).
(The Stage 12 file then held 14 offline tests and 1 live test; the note's "15 offline" was wrong.)

After the code review (26 findings, 11 regression tests added to `tests/test_stage12.py`, now 25
offline + 1 live): `pytest -m "not live"` → 243 passed (18 deselected); `pytest -m live` → 18 passed.

## Stage 13 (tag `stage-13`)

`tests/test_stage13.py`: 32 offline tests + 1 live test (the tutorial's `test_testset_is_valid`; route
and tool coverage of the set, the seed fixture, `route_ok`, `tools_ok` and `extra_calls` with the
alternatives and `min_calls`, the summaries and the spread, a run that did not finish, a model without
a price, the judge wiring with a stub, the driver on a stub graph — routes and calls from the state, a
budget stop and an error that keep the state reached, one user and one trace file per case, an
approval pause resumed through `run_traced`, the approval limit, the inner loop read when a run was
cut, id-less messages, seeding without a library path — the rescore step and its kept scorings, the
`--only` suffix, a damaged cache file, the failure categories in order with JSON tool errors and run
errors, `required_ids`, the hand-grading pick and agreement, the whole-word phrase bonus, the
`search_abstracts` fix, the retrieval-miss rule; 1 live test = the judge accepts an answer that matches
the reference and rejects one that contradicts it).

At the first Stage 13 commit (d08d0c8, 13 offline tests): `pytest -m "not live"` → 256 passed. After
the two fixes and the first note (f382036, 16 offline + 1 live): `pytest -m "not live"` → 258 passed
(19 deselected). After the code review (35 findings, 16 regression tests added; commit 4be697b):
`pytest -m "not live"` → 275 passed (19 deselected, 26 s); `pytest -m live` → 19 passed (103 s).

## Stage 14 (tag `stage-14`)

`tests/test_stage14.py`: 116 offline tests (49 test functions, some parametrised) + 1 live test (the attack set and
every rule clause; the instructor's `test_direct_injection_blocked` and `test_no_cross_user_memory`, adapted; the
injection patterns with look-alikes and evasions; the judge's wrapping and fail-open; authorization by role and fail-
closed roles; the write-argument models; the three limits incl. the planner; per-user libraries and export folders;
the resume owner check; sanitising; output_guard's PII, link and leak handling; wiring; 1 live test = the judge blocks
a request for another user's papers and passes a plain save). Six earlier assertions were updated (Stages 7, 8, 9,
10 (two), 12; Stage 11 gained an explicit assertion), each with its reason in the test.

At commit 926db29 (guards, before the review): `pytest -m "not live"` → 344 passed. After the review fixes
(be83eb1, the measured code): `pytest -m "not live"` → 391 passed (20 deselected).

At the stage-14 tag (the measured code plus run.py /adopt, the report generator and the note): `pytest -m "not live"` →
391 passed (20 deselected); `pytest -m live` → 20 passed (76 s).

## Stage 15 (tag `stage-15`)

`tests/test_stage15.py`: 28 offline tests + 2 live tests (the tutorial's `test_retry_is_bounded`; the checker's filters,
wrapping and evidence per route; skips and fail-open; a retry fixed on the second pass; an abstention exactly at the
recursion limit; the per-request reset; a RAG retry; the off switch; a retry pass that tries to write; the outcome
partition, per-model prices and the report's decision rule; 2 live = the real validator flags an invented section and
an off-topic paper and passes a supported author answer). One earlier test changed: none (conftest keeps REFLECTION=0).

At 8e50bd9 (before the review): `pytest -m "not live"` → 410 passed. After the review fixes (27cc39f, the measured code):
`pytest -m "not live"` → 419 passed (22 deselected); the two live Stage 15 tests passed in 3 of 3 runs.

At the stage-15 tag (the measured code with the default of REFLECTION switched to off, the report and the note):
`pytest -m "not live"` → 419 passed (22 deselected); `pytest -m live` → 22 passed (100 s).

## Stage 16 (tags `stage-16-loop` and `stage-16`)

`tests/test_stage16.py`: 96 offline tests (the tutorial's `test_gate_blocks_less_safe_change`, and what it means for
the instructor-shaped state; every gate check rejecting on its own; an invalid measurement being inconclusive; the
scores read from harness-shaped files; v001 reproducing the Stage 15 prompts and leak registry byte for byte; the
schema and proposal policy; the improvement graph with a stub proposer, harness and pre-check: a gate pass waiting for
the human, approval deploying v002, rejection, a malformed decision, a gate failure, an invalid proposal, a failed,
refused or interrupted measurement, repeats, a stale approval, a changed candidate, rollback; the hash chain and its
head). Earlier tests changed: `tests/conftest.py` ignores AGENT_CONFIG; one Stage 15 test accepts the longer env
allowlist.

At 5b54963 (before the first review): `pytest -m "not live"` → 472 passed. After the first review's fixes (8578059):
501 passed. After the second round (5afbb67 = tag `stage-16-loop`, the measured code): `pytest -m "not live"` → 516
passed (22 deselected); `pytest -m live` → 22 passed (108 s).

At the stage-16 tag (the measured code plus the results, the log and the notes; no code change after
`stage-16-loop`): `pytest -m "not live"` → 516 passed (22 deselected).

## Today's re-run (2026-12-15)

Every tag was exported (`git archive`) into a scratch folder with the local `.env` copied in, and its whole suite run
with the project venv (`python -m pytest tests/ -q`, live tests included). Then `main` was cloned from GitHub into a
fresh venv (`pip install -r requirements.txt`) and run the same way, and once more offline (`-m "not live"`,
`S2_LIVE=0 ARXIV_LIVE=0`). Tag code is unchanged; the results are today's.

| tag | commit | result |
|---|---|---|
| stage-01 | 51d3e3a | 2 passed |
| stage-02 | 1ab6b55 | 2 passed |
| stage-03 | 16f77b2 | 4 passed |
| stage-04 | ee29083 | 7 passed |
| stage-05 | e996a70 | 15 passed |
| stage-06 | d702f21 | 75 passed |
| stage-07 | 7457c14 | 86 passed |
| stage-08 | 950bcc6 | 99 passed |
| stage-09 | b2d8326 | **1 failed**, 178 passed |
| stage-10 | 71309c4 | 195 passed |
| stage-11 | c3ddcd8 | 235 passed |
| stage-12 | d69300f | 261 passed |
| stage-13 | 6db688c | 294 passed |
| stage-14 | 656fc4d | 411 passed |
| stage-15 | cabe9f5 | 441 passed |
| stage-16 | a2c6c1e | 538 passed |
| clean clone of `main` (a2c6c1e), fresh venv | a2c6c1e | 538 passed |
| same clone, offline only | a2c6c1e | 516 passed (22 deselected) |

The `stage-09` failure is the live test `tests/test_stage05.py::test_loop_uses_two_tools` (the same failure as on
2026-12-14, when the cause below was confirmed by printing the chosen intent; today's run did not re-check it). At that tag the intent router now classifies its request ("Find the paper that introduced Sentence-BERT and give
me its BibTeX entry.") as `multi_step`, so the planner node answers and no tool-call messages reach the parent state, and the
assertion on `search_papers` and `format_citation` fails. It passed when the tag was made and passes at `stage-10` and
later, where the complexity router sends the request to the loop. The tag's code did not change; the model's routing
did. The tag is not moved.
