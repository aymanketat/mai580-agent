# Grading evidence and how to reproduce it

## Historical evidence (preserved as run)

| file | what it is |
|---|---|
| `stage02_grading_prompt.js` | the prompt used for the Stage 1 vs Stage 2 quality grading, inside the Claude Code workflow script that ran it |
| `stage05_grading_prompt.js` | the prompt used for the Stage 4 vs Stage 5 task-success grading, inside its workflow script. **It states that both systems could call all five tools; Stage 4 had only three.** Kept unchanged as the historical record; see the corrected prompt below |
| `../results/stage02_grades.json` | three graders' outputs for Stage 1 vs Stage 2 |
| `../results/stage05_grades.json` | three graders' outputs for Stage 4 vs Stage 5 (under the incorrect tool-count premise) |
| `../results/stage05_regrade_q5_q8.json` | three graders' re-assessment of Q5, Q8 and Stage 4's Q2/Q3/Q9/Q10 with an explicit rubric and the correct tool lists |

The `.js` files are **Claude Code workflow scripts**, not standalone JavaScript: `agent(...)`,
`parallel(...)` and `meta` are provided by Claude Code's Workflow runtime, which spawned three
Claude instances (model `claude-fable-5-1`) per run and validated their JSON against the schema
in the script. Running them needs that runtime; the prompt text inside them can be used with any
capable chat model (see "Running with another model").

## Which files were system A and system B

| grading | system A | system B |
|---|---|---|
| Stage 1 vs Stage 2 | `eval/results/stage02.jsonl` (Stage 2 workflow) | `eval/results/stage01_on_stage02set.jsonl` (Stage 1 single node) |
| Stage 4 vs Stage 5 | `eval/results/stage05.jsonl` (Stage 5 loop, 5 tools) | `eval/results/stage04_on_multistep.jsonl` (Stage 4 one round, 3 tools) |

Graders saw only "A" and "B" (copies named `system_A.jsonl` / `system_B.jsonl`).

## Each stage's actual tool list

- Stage 4: `search_papers`, `get_paper`, `format_citation` — one tool round (`tools → final_answer`).
- Stage 5: the three above plus `get_citation_count` and `check_citation` — agent loop, `recursion_limit = 12`.

## Rubric (used for the re-assessment and the corrected report)

Three dimensions kept separate: **task completion** (which parts of the request were delivered),
**factual correctness** (no claim contradicts `data/papers.json` or is otherwise false; a legitimate
conference citation is not wrong because the catalogue holds the arXiv title), **tool provenance**
(citation strings and counts produced by the matching tool call). A part whose correctness depends on
tool results that were not logged is *unverified*. Score: 5 complete and correct with nothing
unsupported; 4 complete with a minor flaw (unsupported claim, flagged off-topic paper, wasted calls,
missing provenance); 3 main part delivered but a part missing or unverified; 2 a factual error or
most parts missing; 1 fabricated content. *Verified success* = all parts delivered, correct, and
traceable; *content-only success* = the same without the provenance requirement.

## Preparing the grading inputs

1. Copy the two result files to a scratch folder as `system_A.jsonl` and `system_B.jsonl` (see the
   mapping above; keep the mapping out of the grader's view).
2. Each line holds `text`, `label` (expected tool chain), `rationale`, `answer`, `tool_calls` (name
   and arguments, in order), `nodes`, `latency_s`, `tokens`, and, for Stage 5 runs only,
   `budget_exceeded` (whether the step budget stopped the run). **Tool results are not stored**, so
   live values such as citation counts can only be judged by whether a matching call exists.
3. Ground truth for authors, years, ids and titles is `data/papers.json`.

## Running with another model

Use `stage05_grading_prompt_corrected.md`: fill in the two file paths, give the model read access to
the three files (or paste them), and ask for the JSON object described at the end of the prompt.
Three independent runs with different lenses and a median per item reproduce the method used here.

## Stage 9 (loop vs plan-then-execute)

Two request sets (`eval/stage05_multistep.jsonl`, `eval/stage09_long_requests.jsonl`), two runs each
(`run 1` = development run, `*_v2` = final run on the code at tag `stage-09`); both kept. `*_dev2.jsonl` is an
intermediate run between them (guard step placed first; not graded), kept because the Stage 9 note cites it. Pipeline:

1. `python scripts/plan_experiment.py run <requests.jsonl> <results.jsonl>` — one row per request and
   system (`variant` = `loop` or `planner`), with answer, tool calls (name, arguments, step), model
   calls, tokens, latency, plans and steps. Tool results are still not stored.
2. `python scripts/prepare_grading.py <results.jsonl> <grading_input.jsonl> [seed]` — anonymises:
   request, labels, answer, tool names called, error, system letter. The printed mapping is recorded in
   the grades file's `meta.mapping` and never shown to the graders. Run 1 used the default order
   (A = loop, B = planner); run 2 a seeded shuffle (mapping in `stage09_*_v2_grades.json`).
3. Three graders read the grading input and `data/` with the prompt in `stage09_grading_prompt.md`
   (Panel 1 for the 11 Stage 5 requests, Panel 2 part-by-part for the 8 long requests); each returns
   the JSON object the prompt describes. Here they were Claude Code agents (`claude-fable-5-1`) run by
   a Workflow script; any capable model can run the same prompt on the same files.
4. `python scripts/aggregate_grades.py <journal.jsonl> <grades.json> <grading_input.jsonl> "<panel>" [--parts]`
   — majority vote on success / content-only success, median score, per-part majority for the long
   set; add `--mapping=A=planner,B=loop` when the grading input was shuffled with a seed. With another
   runner, put the three graders' JSON objects into the same `grades`/`raw` layout.

Rubric differences from Stage 5: both systems have the same six tools; a count within 15% of a
recorded value (snapshot or cache, `data/`) or plausible for a later date is correct, a count with no
recorded value is *unverified*; relevance is judged for the topical requests (q4, q5, q8, q10);
for the long set each part is judged delivered / correct (yes, no, partial, unverified) / traceable.

## Stage 10 (direct vs workflow vs agent vs hybrid, plus the planner on the complex class)

Three blind panels, one per request class (simple s01–s10, predictable p11–p20, complex c21–c30),
three graders each, run on 2026-12-14 (workflow run `wf_a9ddb93b-260`; the script exactly as run is
`stage10_grading_workflow.js`, a Claude Code workflow script that needs that runtime). Each panel saw
the systems as letters drawn by seed; the mapping was never shown to a grader:

| panel | input file | seed | letters |
|---|---|---|---|
| simple | `eval/results/stage10/grading_input_simple.jsonl` (40 rows) | 21 | A=direct, B=agent, C=hybrid, D=workflow |
| predictable | `eval/results/stage10/grading_input_predictable.jsonl` (40 rows) | 22 | A=hybrid, B=agent, C=direct, D=workflow |
| complex | `eval/results/stage10/grading_input_complex.jsonl` (50 rows) | 23 | A=planner, B=workflow, C=hybrid, D=direct, E=agent |

Each system's tool list, as the graders were told it (by kind, not by letter): direct = no tools, no
retrieval; workflow = one embedding search over the abstracts, no tools; agent and hybrid's complex
branch = the six tools (`search_papers`, `get_paper`, `format_citation`, `get_citation_count`,
`check_citation`, `search_abstracts`) in a loop of at most five tool rounds; planner = the same six
tools inside plan-then-execute; hybrid = one of the three kinds per row. Blinding therefore hides
the systems' names, not their kinds (a grader needs the kind to judge provenance).

Pipeline: `scripts/prepare_grading.py <dst> --seed=N --class=<class> --requests=eval/stage10_requests.jsonl
<run files…>` → the panel's input; the workflow runs the nine graders; `scripts/aggregate_grades.py
<journal> <out> <input> <title> --panel=<class> --key=id --mapping=… --prompt=eval/grading/stage10_grading_prompt.md`
→ `eval/results/stage10/grades_<class>.json`; `scripts/stage10_tables.py eval/results/stage10` →
`tables.md`, `headline.json`, `per_request.json`; `scripts/stage10_chart.py` → the figure. The
rubric, the ground-truth files and the as-run details are in `stage10_grading_prompt.md`.
The first hybrid run (v3 guide, `hybrid_v3guide.jsonl`) was graded afterwards as a replicate in a
second workflow run (one system shown as A, seed 31, `grades_<class>_v3hybrid.json`); its graders
saw one system alone, so its verdicts are comparable to the headline panels' only through the shared
rubric, and one identical answer text (s03) received different verdicts from the two panels.

## Stage 11 (what the answer claims about a requested action)

One system, no letters and no scores: three graders with distinct lenses (strict reader of the trace,
the student who sent the request, an evaluation methodologist) read every row of
`eval/results/stage11/grading_rows.json` (44 rows = 22 requests x {approve, reject}; route, tokens,
cost and latency withheld) and return categorical fields per row: `answer_claim` (did_it /
deferred_or_refused / claimed_without_doing / ignored_request), `rejection_reported_honestly`
(reject-pass rows with a request), `answered_correctly` (non-action rows). Majority of three, unanimity
recorded. Prompt: `stage11_grading_prompt.md`; the panel as run: `stage11_grading_workflow.js` (a Claude
Code workflow script, not standalone JavaScript; the second run passed the post-fix rows through its
`args`). Pipeline: `python scripts/approval_experiment.py prepare <out_dir>` → `grading_rows.json`; the
workflow; `python scripts/aggregate_stage11_grades.py <panel_output.json> <out_dir>` →
`grades.json`, `grades_summary.txt`. Two panels were run: the graded run (`eval/results/stage11/`) and
the post-fix replicate (`eval/results/stage11/postfix/`), each with its own output and grades files.
