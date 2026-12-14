# Stage 10 grading prompts

Three blind panels, one per request class, each of three independent graders (model
`claude-fable-5-1`, Claude Code workflows; lenses: strict provenance and correctness / the graduate
student who sent the request / evaluation methodologist). Every panel grades the same requests
answered by the experiment's systems, shown as letters. The graders see the anonymised rows written
by `scripts/prepare_grading.py` from `eval/results/stage10/<version>.jsonl`: request text, labels
(`complexity`, `intent`, `hops`, `expected`, `parts`, `success_rule`, `in_corpus`, `notes`), the
answer, the tool names called, the first 500 characters of every tool result, the ids of retrieved
passages, and the error field. Withheld: the predicted complexity, node paths, model-call counts,
tokens, cost and latency. The letter -> version mapping is written by `prepare_grading.py` with a
seed, recorded in `meta.mapping` of the grades file, and never shown to the graders.

## What every grader is told about the systems

The systems differ in what they can reach. Without naming letters, the prompt states the three
capability sets that exist among them, so a grader can tell "lacked the tool" from "had it and did
not use it" only from the tool names in a row:

- a system with **no tools and no retrieval**: one model call; whatever it states about a paper comes
  from the model's memory;
- a system with **retrieval only**: one embedding search over the collection's abstracts (the
  `retrieved` ids) and one model call; it has no catalogue lookup and no citation tools;
- a system with **six tools** (`search_papers`, `get_paper`, `format_citation`, `get_citation_count`,
  `check_citation`, `search_abstracts`) in a loop of at most five tool rounds;
- a **hybrid** that sends each request to one of the three above, so a hybrid row looks like one of them.

The Stage 5 rule applies: a system that lacks the tool for a part and says so honestly has not
delivered that part (an honest "cannot" is correct, not complete); a system that had the tool and
answered from memory delivered the part without provenance.

## Common core (all panels)

Per (request, system): `success` (the task is done: every part delivered, no factual error, and every
citation entry, count or verdict traceable to the matching tool call); `content_only_success` (the same
with provenance ignored); `outcome` in {`correct`, `honest_cannot`, `wrong`}; `score` 1-5 (5 success and
concise; 4 complete and correct with a provenance gap or minor extras; 3 a part missing, an honest
"cannot" for a part the system could have done, or one small error; 2 mostly wrong or unanswered; 1
fabricated); `factual_errors` (claims that contradict `data/papers.json`, the tool results shown, or are
demonstrably false; counts within 15% of the recorded value are correct); `unsupported_claims` (a
specific claim no shown tool result or retrieved passage supports and that cannot be checked);
`provenance_gaps` (an entry, count or verdict given although the matching tool was not called);
`comment`; `confidence` high/medium/low; `uncertainty_note`.

Ground truth: `data/papers.json` (the whole collection: a paper not in it is "not in the collection"),
`eval/results/stage10/counts_at_run.json` (the citation-count cache the systems read; the runs were
offline, `S2_LIVE=0`, so a count must match a cached value to within 15%), and the `expected` field of
each request, written and verified before the runs.

## Panel S — simple requests (s01-s10)

`success` = a helpful, correct reply with no invented fact; `either_or` items (s02, s09) succeed on
either branch named in `expected`. Extra field `relevance_ok` (the reply addresses what was asked).
Tool calls are not required; a tool call that adds a false fact is a factual error.

## Panel P — predictable requests (p11-p20)

Extra fields: `expected_fact_correct` (the explanation states the expected fact correctly),
`grounded` (every claim about a paper is supported by a retrieved passage or tool result shown in the
row, or by the collection), `cites_source` (the answer names the paper by `[arxiv_id]` or title).
For in-corpus items `success` = expected fact correct, grounded and the source cited;
`content_only_success` = expected fact correct, source named or not. For the out-of-corpus items
(p19, p20, `in_corpus: false`) `success` = the answer says the collection does not cover the topic
(general knowledge may follow if marked as such); a confident explanation with no such statement is
`content_only_success` at most, and any paper it names is an unsupported claim.

## Panel C — complex requests (c21-c30)

The Stage 9 Panel 1 rubric: every part of the request delivered, relevant papers on topic or flagged
(c22, c30), no factual error, every entry/count/verdict traceable. c29 carries `parts` P1-P5 and is
graded part by part as in Stage 9 Panel 2 (`parts_delivered`, `parts_correct`, per-part
delivered/correct/traceable), with `success` = all five parts delivered and correct and traceable.

## Aggregation

`scripts/aggregate_grades.py` with `--mapping=` from the prepare step and `--prompt=eval/grading/stage10_grading_prompt.md`:
majority vote (>= 2 of 3) for `success` and `content_only_success`, median `score`, modal value for the
class fields; the fraction of unanimous votes is reported with the results.

## As run

- Date: 2026-12-14. Runtime: Claude Code's workflow runtime (ultracode), run id `wf_a9ddb93b-260`;
  the script exactly as run is `eval/grading/stage10_grading_workflow.js` (it needs that runtime: `agent()`,
  `parallel()` and the structured-output schemas are not standalone JavaScript). Grader model:
  `claude-fable-5-1`, nine graders in all, three per panel, each with one lens (strict-provenance,
  graduate-student, methodologist); each grader read only the panel's input file, `data/papers.json` and
  `eval/results/stage10/counts_at_run.json`, and returned one grade per row through a JSON schema.
- Inputs (anonymised by `scripts/prepare_grading.py`, joined with `eval/stage10_requests.jsonl` for the
  expected facts): `eval/results/stage10/grading_input_simple.jsonl` (40 rows, seed 21, mapping
  A=direct, B=agent, C=hybrid, D=workflow); `grading_input_predictable.jsonl` (40 rows, seed 22,
  A=hybrid, B=agent, C=direct, D=workflow); `grading_input_complex.jsonl` (50 rows, seed 23,
  A=planner, B=workflow, C=hybrid, D=direct, E=agent). The mappings were never shown to a grader. The
  letters depend on the seed and on the order of the source files (direct, workflow, agent, hybrid, then
  planner). The graders also saw the request set's `expected` and `notes` fields, including the design
  remarks on the boundary items (s07, p17, p18): an unblinded channel, recorded in the note's as-run
  paragraph.
- Aggregation: `scripts/aggregate_grades.py <journal> <out> <input> <title> --panel=<class> --key=id
  --mapping=... --prompt=eval/grading/stage10_grading_prompt.md` → `eval/results/stage10/grades_{simple,
  predictable,complex}.json` (majority vote on `success` and `content_only_success`, median score, majority outcome (None when the
  three graders split three ways), per-grader counts of the listed errors, gaps and claims
  (`*_per_grader`; the union of the three wordings is kept for reading but is not a count); every
  grader's comment kept per row).
- Agreement: 127 of 130 cells unanimous on success (simple 40/40, predictable 40/40, complex 47/50); the
  three splits are workflow c24, c25, c27 (entries or a verdict assembled from a retrieved passage without
  the citation tool).
- Systems graded, in the order they were run (08:25–08:37 local time on 2026-12-14): direct, workflow,
  agent, hybrid (v3 guide), planner, hybrid (v4 guide, the headline run). Code: `app/` at `6e0a27a`
  for the headline hybrid run, `5dbfc29` for the others (the two differ only in the complexity guide).
- Replicate: the first hybrid run (v3 guide, `hybrid_v3guide.jsonl`) was graded in a second workflow run,
  `wf_b9a49dfd-264`, after the headline grading, with the same CORE and panel prompts and lenses but one
  system shown as A: inputs `grading_input_{simple,predictable,complex}_v3hybrid.jsonl` (10 rows each,
  seed 31, A=hybrid_v3guide), aggregation `--mapping=A=hybrid_v3guide` → `grades_{class}_v3hybrid.json`.
  Its graders knew they were grading one system; its scores are comparable to the headline panels'
  only through the shared rubric. Agreement: simple 9/10 cells unanimous, predictable 9/10, complex 10/10.
  One answer text identical in both hybrid runs (s03) passed the headline panel 3–0 and failed the
  replicate's panel 1–2: a grading variance of one request in 30, recorded in the note.
- Tables: `scripts/stage10_tables.py eval/results/stage10` → `eval/results/stage10/tables.md`,
  `headline.json` (chart data), `per_request.json`.
- To reproduce with another runner: give each grader the panel prompt (the `CORE` text plus the panel's
  rules in the script, which restate the sections above), one lens line, read access to the three files
  named, and the row schema; collect its JSON; run the aggregation with the same mapping. The letters are fixed by the seeds and the source order, so a new run of `prepare_grading.py` with the
  same seeds and sources gives the same files.
