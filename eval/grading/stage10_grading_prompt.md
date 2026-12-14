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

(filled in after the panels have run: workflow ids, seeds, mappings, grader files)
