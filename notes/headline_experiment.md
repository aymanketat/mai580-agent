# Headline experiment: four architectures plus the final system, 3 runs × 30 requests

New results, measured on 15 December 2026. The pre-registration (`eval/results/headline/prereg.md`) and the harness
(`scripts/headline_experiment.py`) were committed and pushed as `c72b9c9` before any run or judge call. The raw rows,
judge verdicts, validation, `summary.json`, `table.md` and the chart are in `eval/results/headline/`.

This experiment answers the course's headline requirement (launch slides, "The Headline Experiment of Your Report";
plan §6): direct LLM vs deterministic workflow vs autonomous agent vs hybrid, at least 30 requests in three
complexity classes, each version run 3 times, with mean and spread of task success, tokens per request, latency p50
and cost per request. The Stage 10 comparison (`notes/M2_detailed.md`) ran each system once; it stays as recorded.

## Design (as pre-registered)

- **Requests.** The 30 Stage 10 requests (10 simple, 10 predictable, 10 complex), with their labels and expected
  facts unchanged from 14 December.
- **Systems, all on one commit (`c72b9c9`):**
  - `direct`, `workflow`, `agent` and `hybrid`: the Stage 10 wiring built with today's nodes. That means the v001
    prompts, ten tools, the approval gate and the Stage 14 tool checks, with no memory nodes and no guard nodes.
  - `final`: the deployed system `run.py` serves, with input guard, profile, router, the three architectures,
    `remember` and output guard. Validation is off by the Stage 15 rule. Each request runs on a fresh thread and a
    fresh user.
- **Runs.** 3 runs per system, requests one after another, with the system order rotated in each run.
- **Data.** Offline (`S2_LIVE=0`, `ARXIV_LIVE=0`); `gpt-4.1-mini` at temperature 0.
- **Smoke test.** `run0` (3 requests × 5 systems) was excluded from the results.

**Grading.** One automated judge (`gpt-4.1-mini`, temperature 0, structured output, prompt `headline-v1`) applies the
Stage 10 rubric to every row, blind to the system name:

- **Verified success:** every part delivered, no factual error, and every citation entry, count or verdict traceable
  to the matching tool call.
- **Content-only success:** the same, with provenance ignored.

**Judge validation (done before any new row was judged).**

- **Result.** On the 120 historical Stage 10 rows the judge agreed with the Stage 10 panels' majority on verified
  success in **109 of 120 rows (90.8 %, Cohen's kappa 0.773)**. The pre-registered bar was ≥ 85 % and ≥ 0.6, so prompt
  v1 was frozen without revision. Content-only success agreed in 112 of 120 rows (93.3 %, kappa 0.798).
- **Disagreements.** 9 of the 11 are rows the judge accepted and the panels did not, and 6 of those 9 are direct rows:
  p11, p13, p15, p16, p17 and c27.
  - The judge credits a correct fact stated from memory, with no tool call, as verified success (five predictable
    requests and c27). The panels did not.
  - So **the judge is more lenient than the panels on the direct system**: 16 against 10 historical successes.
    Direct's figures below are likely overstated by a similar amount.
  - On the other three systems the judge's totals are within 1 of the panels'.

## Results (mean ± SD [min–max] over 3 runs)

| system | verified success /30 | content-only /30 | input tok./req | output tok./req | latency p50 (s) | cost/req ($) | cost per solved ($) |
|---|---|---|---|---|---|---|---|
| Direct LLM | 17.7 ± 1.2 [17–19] | 20.7 ± 0.6 [20–21] | 199 | 96 | 1.74 [1.69–1.81] | 0.00023 | 0.00040 |
| Deterministic workflow (RAG) | 18.7 ± 1.2 [18–20] | 20.0 ± 1.0 [19–21] | 1 081 | 83 | 1.83 [1.69–2.11] | 0.00057 | 0.00091 |
| Autonomous agent (ReAct loop) | 27.7 ± 0.6 [27–28] | 28.7 ± 0.6 [28–29] | 3 769 | 171 | 3.88 [3.76–4.03] | 0.00178 | 0.00193 |
| Hybrid (complexity router) | **29.0 ± 0.0 [29–29]** | 29.0 ± 0.0 [29–29] | 3 055 | 126 | 3.50 [3.35–3.74] | **0.00142** | **0.00147** |
| Final deployed system (hybrid + guards + memory) | 29.0 ± 0.0 [29–29] | 29.0 ± 0.0 [29–29] | 3 726 | 186 | 5.87 [5.62–6.13] | 0.00179 | 0.00185 |

| system | simple /10 | predictable /10 | complex /10 | factual-error claims flagged by the judge (mean per run) | solved in all 3 / in none |
|---|---|---|---|---|---|
| Direct LLM | 10.0 | 7.0 [6–8] | 0.7 [0–1] | 9.3 | 16 / 11 |
| Deterministic workflow (RAG) | 6.3 [6–7] | 10.0 | 2.3 [2–3] | 5.7 | 18 / 10 |
| Autonomous agent (ReAct loop) | 10.0 | 8.0 | 9.7 [9–10] | 0.3 | 27 / 2 |
| Hybrid (complexity router) | 9.0 | 10.0 | 10.0 | 0.0 | 29 / 1 |
| Final deployed system | 9.0 | 10.0 | 10.0 | 0.0 | 29 / 1 |

- **Costs** are at list prices. With cached input at the cached price they are $0.00023 / $0.00057 / $0.00133 /
  $0.00125 / $0.00162 per request.
- **Reliability.** There were no budget stops, errors, guard interventions or approval pauses in any of the 450 runs.
- **Routing.** The hybrid's and the final system's classifier put 28 of 30 requests in the labelled class in every
  run. s07 went simple → predictable and p18 went predictable → complex.

Chart: `eval/results/headline/headline_chart.svg` (label placement in `write_chart` was adjusted after the runs, presentation only; the data are those of `summary.json`). It plots mean successes against mean cost per request on a log
scale, with min–max bars.

## Hypotheses (pre-registered; tested on the means)

| hypothesis | result |
|---|---|
| H1 the agent has the highest mean verified success of the four architectures | **Not supported.** The hybrid is higher (29.0 against 27.7); the run ranges do not overlap. |
| H2 the hybrid is within 2/30 of the agent at a lower mean cost per request | **Holds.** It is +1.3 and $0.00142 against $0.00178, 20 % cheaper. |
| H3 direct has the lowest mean verified success | **Holds.** 17.7 is lowest, but the range overlaps the workflow's (17–19 against 18–20), and the judge's leniency on direct (above) means the true gap is likely larger. |
| H4 the final system is within 2/30 of the hybrid at a higher cost | **Holds.** Success is equal (29.0); cost is +26 % ($0.00179 against $0.00142) and p50 latency +2.4 s (5.87 against 3.50 s). |

## Which version gives the best reliability for the cost?

By the pre-registered decision rule, the **hybrid**:

- It has the highest mean verified success (29.0, tied with the final system), at the lower cost of the two.
- The agent is not within 2 of it at a lower cost: the agent is $0.00178 against the hybrid's $0.00142.
- The hybrid's cost per solved request is $0.00147. The agent's is $0.00193, 31 % more.

The final system buys its guards and memory for 26 % more money per request and 2.4 s more median latency. It
loses nothing in success on these 30 benign requests: no guard intervened. The security benefit is measured
separately, in Stage 14's attack set.

**Where the hybrid does worse than the best single system: s07 only, in all three runs.**

- s07 asks: "What does 'ablation study' mean in a machine-learning paper?"
- The router sends it to the RAG workflow (predictable), which answers "The collection does not cover the definition
  of 'ablation study'". The direct system and the agent define it correctly in every run.
- This is the same boundary request Stage 10 identified: the request set itself labels a predictable prediction for
  it a "tolerable misroute".
- The hybrid gains over the agent on p19 and p20, which are out-of-corpus: the RAG workflow states that the
  collection does not cover them. The agent answers both from general knowledge in all three runs: on p19 without
  any tool call or caveat; on p20 it says its search returned nothing relevant, then explains Mamba from memory.
  The agent also missed c28 in one run (run 1), which the hybrid solved in all three.

**Compared with Stage 10's single run.** These are new measurements with a different grader, so they are not a
re-test of the old numbers. The hybrid moved from 27/30 to 29.0, the agent from 28 to 27.7 and the workflow from 18
to 18.7. Direct moved from 10 to 17.7, mostly because of the judge's leniency on memory answers (validation above).

## Limitations

- **The judge.** It is the same model as the systems under test. Its validation is against LLM panels, not human
  grades, and the validation rows come from the older Stage 10 code. No result here was graded by the student.
- **Run count.** Three runs per system. No significance test is claimed; spreads are reported as SD and min–max.
- **Request set.** These are the Stage 10 requests. The router guide in use (v5: Stage 10's v4 plus the Stage 11 `action`
  clause; none of these requests is an action or library request) rests on v4, which was written while the Stage 10 runs
  on these requests were under way, and was adopted on tuning-set and development-set measurements (Stage 10
  amendment, `notes/M2_detailed.md`). The hybrid's routing on this set is therefore not fully out-of-sample.
- **Data.** Offline: citation counts come from the cache and snapshot, so the live Semantic Scholar path is not
  measured.
- **Spend.** $0.9606 in total: $0.5432 for the runs (including the $0.0219 smoke test) and $0.4174 for the judge
  (including the $0.1139 validation). The cap was $2.00.
