# Headline experiment: pre-registration (15 December 2026)

Written and committed **before any run or judge call** of this experiment. Course requirement (launch slides,
"The Headline Experiment of Your Report"; plan §6): direct LLM vs deterministic workflow vs autonomous agent vs
hybrid, at least 30 requests (simple, predictable, complex), each version run 3 times on the same requests,
mean and spread of task success, tokens per request, latency p50 and cost per request, one table and one chart.

## What already exists and why this is run

- **Stage 10** (`eval/results/stage10/`) ran the four systems on these 30 requests **once**, on commit `5dbfc29` (direct, workflow, agent) and `6e0a27a`
  (hybrid; the two differ only in the complexity guide).
  Grading was done by three blind panels of three LLM graders.
- **Stage 13** ran three repeats, but of different versions (stage-03, stage-05, stage-10, current) and on a
  different set (48 cases). It had no direct-LLM arm.
- Neither experiment meets the 3-run, four-architecture requirement. This experiment fills that gap.
  Historical results are not changed.

## Design

- **Requests.** The 30 Stage 10 requests in `eval/stage10_requests.jsonl` (10 simple, 10 predictable, 10 complex).
  Their labels and `expected` facts were written and verified on 2026-12-14 and are not changed.
- **Systems.** All are run on the same commit, which is recorded in each run's `meta.json`.
  - `direct`, `workflow`, `agent` and `hybrid` are built by `app.graph.build_version(name)`. These are the Stage 10
    wirings (no memory nodes, no input or output guard nodes; the hybrid is the complexity classifier plus the three
    architectures), built from today's nodes: the config v001 prompts, and an agent loop with ten tools (the six
    read tools and the four library tools), the Stage 11 approval gate and the Stage 14 checks on tool calls. They
    are therefore not the Stage 10 code, and the Stage 10 numbers are not expected to reproduce exactly.
  - `final` is the deployed system that `run.py` serves: `build_graph` with the deployed config v001, so it has the
    input guard (with its LLM injection judge, `INJECTION_JUDGE=1`, the default), the profile nodes, the router, the
    three architectures, `remember` and the output guard. Validation is off, following the pre-registered Stage 15
    rule (`REFLECTION=0` and `reflection=False`). The script pins both settings.
  - Each `final` request runs on its own fresh thread with its own fresh user (`headline-r<rep>-<id>`), so no memory
    carries from one request to the next.
  - `final` is the fifth row, which answers the slide's "hybrid (your final)". `hybrid` is the like-for-like
    architecture row.
- **Repeats.** 3 runs per system (`run1` to `run3`). The system order rotates by one place in each run (`run1`
  direct first, `run2` workflow first, `run3` agent first), so drift in API latency or prompt caching does not line
  up with one system. The order is recorded in each run's `meta.json`. Requests run one after another, so latency is not affected by
  concurrency.
- **Data.** Offline throughout: `S2_LIVE=0`, `ARXIV_LIVE=0`, and a cache TTL that never expires. The script pins these
  values, so neither the shell nor `.env` can change them. Citation counts
  come from the cache or the committed snapshot, and each run copies its count cache to `counts_at_run.json`.
- **Model.** `gpt-4.1-mini` at temperature 0 for every system, `text-embedding-3-small` for retrieval. A run refuses
  to start if `OPENAI_MODEL` names another model.
- **Harness.** `scripts/headline_experiment.py`. Its `run_one` is the Stage 10 harness's, with a thread config and
  runtime context added for `final`. Cost is recorded at list prices, and also with cached input at the cached price.

## Metrics, per system and run, then mean, SD and min–max over the 3 runs

- verified success /30 (primary)
- content-only success /30
- success per class /10
- input and output tokens per request
- latency p50 (and p95)
- cost per request (list price and cached price)
- cost per solved request
- budget stops, errors and factual errors
- guard interventions (a request whose recorded `safety_status` is not `ok`: refused by the input guard, a tool call
  denied or limited in the loop, or an answer changed by the output guard) and approval
  pauses (a write tool's approval request ends a run with no answer). These are reported because they can make
  `final` look worse for reasons that are not the architecture.
- classifier accuracy /30 (`hybrid` and `final` only)
- per request: solved in all runs, or in none; the number of successful runs per request and system; and the requests
  on which `hybrid` (and `final`) succeeded in fewer runs than the best of `direct`, `workflow` and `agent`

## Grading

- **Judge.** One automated judge: `gpt-4.1-mini`, temperature 0, structured output, prompt version `headline-v1`
  (in the script).
- **Rubric.** The Stage 10 rubric (`eval/grading/stage10_grading_prompt.md`): verified success, content-only success,
  and the class rules for simple, predictable and complex requests.
- **What the judge sees.** The request and its labels (the fields the Stage 10 panels saw), the answer, the tool
  names, the first 500 characters of each tool result, the retrieved ids, the error field and the budget-stop flag.
  As ground truth it sees the id, year and title of all 23 papers in the collection, the full catalogue records
  (with whole abstracts) of up to 12 papers named in the answer, the labels or the tool results, and the recorded
  citation counts of those papers.
- **Blind.** The judge does not see the system name, path, tokens, cost or latency.
- **Cache.** Verdicts are cached by a hash of the prompt and the full judge input, so two rows with the same answer,
  tool trace and retrieved ids get the same verdict.

## Judge validation (before any new row is judged)

1. The judge grades the 120 historical Stage 10 rows (4 systems × 30), and its verdicts are compared with the
   Stage 10 panels' majority verdicts. The comparison reports agreement, Cohen's kappa and the per-system totals
   (`validation_headline-v1.json`).
2. **Rule.** If agreement on verified success is ≥ 85 % **and** Cohen's kappa is ≥ 0.6, the prompt is frozen as is.
   (Kappa is required because the panels' success rate is 83/120, so a judge that always says yes would already
   reach 69 % agreement.)
   If it is lower, the disagreements may be read and the prompt revised **once**. That revision is recorded as
   `headline-v2` with the reason, and the validation is repeated and reported. The prompt is then frozen whatever
   the second result. If the frozen prompt still misses either threshold, the report states that the judge is
   **not validated** and shows the judge-versus-panel totals per system next to the results.
3. These 120 historical rows are the only material used to tune the judge. No new-run verdict is read before the
   prompt is frozen.
4. **Limitation, stated in advance.** The Stage 10 panels were themselves LLM graders. Agreement shows consistency
   between two automated graders, not human ground truth. The judge is the same model as the systems under test
   (`gpt-4.1-mini`), which invites a self-preference criticism. A stronger judge would have exceeded the budget.
   Validation against panels of a different model family is the mitigation, and the risk is reported. The validation
   rows come from the older Stage 10 code (six tools), so agreement there only partly carries over to the new rows.
5. Each prompt version writes its own `validation_<version>.json`, so a revision never overwrites the first result.
   If the prompt is revised, both results are reported. The second is in-sample, because it is measured on the same
   120 rows that were read to revise the prompt, and it is labelled as such. `judge` refuses to run until the
   current prompt version has been validated.

## Hypotheses (from the Stage 10 single run)

All four use the mean over `run1` to `run3` of verified success /30 (`summary.json`:
`systems.<s>.agg.success.mean`) and of the list-price cost per request (`agg.cost_per_req.mean`).

- **H1.** `agent` has the highest mean verified success of `direct`, `workflow`, `agent` and `hybrid`. It must be
  strictly higher than each of the other three, so a tie does not support H1.
- **H2.** |mean(`hybrid`) − mean(`agent`)| ≤ 2 and `hybrid` has a lower mean cost per request than `agent`.
- **H3.** `direct` has a strictly lower mean verified success than each of `workflow`, `agent` and `hybrid`.
- **H4.** |mean(`final`) − mean(`hybrid`)| ≤ 2 and `final` has a higher mean cost per request than `hybrid` (guards
  and profile nodes).
- **Testing.** `aggregate` evaluates the four hypotheses into `summary.json` (`hypotheses`). A hypothesis holds if
  the means satisfy it. Where the run ranges (min–max) overlap, the report says so. With 3 runs no significance
  test is claimed.

## Question the report answers

Which version gives the best reliability for the cost? **Decision rule.** Take the system with the highest mean
verified success. Any system within 2/30 of it that has a lower mean cost per request is preferred. If two remain,
the lower mean cost per solved request wins. This applies to all five rows; `final` is reported against `hybrid`
as the cost of its guards and memory.

The report also says on which requests the hybrid does worse than the best single system (per-request success
counts). It reports `final` both as measured and, as a secondary figure, with its guard interventions and approval
pauses listed per request.

## Budget

- **Cap.** $2.00 in total for the runs and the judge, enforced in the script, which stops before a call once the
  recorded spend reaches the cap.
- **Expected.** About $0.45 for the runs and $0.50–0.90 for the judge, including the validation.

## Order

1. Commit this file and the script.
2. Smoke test on 3 requests × 5 systems (`run --rep 0 --only ...`), saved as `run0` and **excluded** from the
   results. Its cost counts towards the cap.
3. Validate the judge.
4. Run `run1` to `run3`.
5. Judge all rows.
6. Aggregate into the table, chart and `summary.json`.
7. Audit the numbers.
8. Write it up in the notes.
