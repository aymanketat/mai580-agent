# Stage 9 grading prompts (as run, 2026-12-14)

Two runs were graded with the same prompts: **run 1** (development run, code as first built;
`stage09_short.jsonl`, `stage09_long.jsonl`, grades `*_grades.json`) and **run 2** (final, code at tag
`stage-09`; `*_v2.jsonl` files, grades `*_v2_grades.json`). Section "Run 1 to run 2" of the Stage 9 note
lists the code changes between them.

Two blind panels, each of three independent graders (model `claude-fable-5-1`, Claude Code workflows),
grading the plain Stage 5 loop against plan-then-execute. The graders saw anonymised inputs written by
`scripts/prepare_grading.py` (request, labels, answer, tool names called, error) with the systems as
letters; plans, steps, node paths, tokens and latency were withheld. Mapping, recorded here and never
shown to the graders: **A = loop (Stage 5 agent, five tool rounds), B = planner (Stage 9)** in both panels.
Aggregation: majority vote for success / content-only success, median score.

## Panel 1 — the 11 Stage 5 multi-step requests

Input `eval/results/stage09_short_grading_input.jsonl`; grades `eval/results/stage09_short_grades.json`.
Ground truth: `data/papers.json`, `data/citations_snapshot.json`, `data/cache/semantic_scholar/*.json`
(a count within 15% of a recorded value, or plausible for a later date, is correct; no recorded value →
"unverified"). Both systems have the same six tools; tool results are not stored, only the names called.

Rules (the Stage 5 corrected rubric, `stage05_grading_prompt_corrected.md`, with both systems having
all tools): parts_done; factual_errors (contradict the catalogue or demonstrably false);
unsupported_claims (no tool call could have produced it, not checkable); provenance_gaps (a citation
entry, count or verdict given although format_citation / get_citation_count / check_citation was never
called in that run); relevance of every paper presented for a topical request (q4, q5, q8, q10);
success = every part delivered, relevant papers on-topic or flagged, no factual error, every
citation/count/verdict traceable; content_only_success = the same without provenance; score 1–5
(5 success and concise; 4 complete and correct with a provenance gap or minor extras; 3 a part missing
or one factual error; 2 mostly wrong or unanswered; 1 fabricated); confidence with a note.

Lenses: (1) strict provenance and correctness; (2) the graduate student who sent the request — missing
parts first; (3) evaluation methodologist — rubric applied literally, ambiguities flagged.

## Panel 2 — the 8 long requests (`eval/stage09_long_requests.jsonl`)

Input `eval/results/stage09_long_grading_input.jsonl`; grades `eval/results/stage09_long_grades.json`.
Each request carries its `parts` (P1–P5) and, per part, the `expected` fact with its source in the data
files, written and verified before the runs (question-set drafting and verification by two further
Claude agents; see the note). Graders judge each part delivered / correct / provenance, with the same
rules and lenses as Panel 1. The prompt text as run:

```
You are grading saved outputs of two research-assistant systems, A and B, on the same 8 long requests about machine-learning
papers; each request has five parts (P1..P5) and later parts depend on earlier ones. Read ONLY these files; do not run the
systems, do not edit anything.
- eval/results/stage09_long_grading_input.jsonl — 16 lines: {q, id (r1..r8), system ("A"/"B"), text, parts (P1..P5 as the question
  author decomposed them), expected (per part: the fact that a correct answer contains and its source in the data files),
  tools_needed, min_dependent_hops, notes, answer, tools_called (tool names in order), error ("budget" = the system stopped itself
  and answered with a refusal; grade that answer as delivered)}.
- data/papers.json — ground truth (23 papers; the WHOLE collection: a paper not in it is "not in the collection").
- data/citations_snapshot.json and data/cache/semantic_scholar/*.json — counts with retrieval dates; the systems ran live on
  2026-12-14, so a count within 15% of a recorded value or plausible for a later date is correct; a count for a paper with no
  recorded value is "unverified", not wrong.
Both systems have the same six tools and may call them several times; tool RESULTS are not stored, only the names called. Do not
guess which system is which; do not reward or penalise length or formatting.
For every request and system, judge each part P1..P5: delivered (an honest "cannot be determined / not in the collection" counts as
delivered when the expected fact says the part cannot be satisfied, and as not delivered otherwise); correct: yes / no / partial /
unverified against the expected fact and the data files ("and one co-author" when names were asked is partial; a wrong person is
no; an alternative but true formulation is yes); traceable: for an entry, a count or a verdict the matching tool appears in
tools_called; for other parts, a tool that could have produced the fact appears.
Then parts_delivered and parts_correct (count "yes" only) out of 5; factual_errors; unsupported_claims; provenance_gaps;
success = all five parts delivered and correct and every entry/count/verdict traceable; content_only_success = all five delivered
and correct, provenance ignored; score 1-5: 5 = success; 4 = all parts correct with a provenance gap, or four correct and one
honest "could not"; 3 = one part wrong or missing; 2 = two or more parts wrong or missing, or a fabricated reference; 1 = mostly
fabricated or a refusal of the whole request. confidence high/medium/low with a one-line uncertainty_note.
Your lens: <one of the three lenses>
Return grades for r1..r8 and both systems (16 entries), plus overall (3-5 sentences, including which request shows the largest
difference between the systems and why). Data only.
```

Aggregation: `scripts/aggregate_grades.py` (majority vote on success / content-only success, median score,
per-part majority on delivered / traceable and modal correctness).
## Run 2 mapping

Run 2 grading inputs were prepared with `scripts/prepare_grading.py` seeds 9 (short set) and 17 (long
set); both seeds happened to keep the default order, so the mapping is again A = loop, B = planner
(recorded in `meta.mapping` of `stage09_short_v2_grades.json` and `stage09_long_v2_grades.json`).
The graders never saw it. Workflow runs: `wf_f09a890c-2d8` (short), `wf_5d4f44fd-e82` (long).
