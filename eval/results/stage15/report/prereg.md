# Stage 15 pre-registration (written before the on/off runs)

**Versions.** One commit, two arms: `stage-15-off` (`REFLECTION=0`, the Stage 14 graph) and `stage-15-on`
(`REFLECTION=1`: validate, at most `MAX_RETRIES = 2` retries, then abstain; validator `gpt-4.1`, agent `gpt-4.1-mini`).
The 48-case Stage 13 test set, three repeats per arm, run one arm after the other, `S2_LIVE=0`, `ARXIV_LIVE=0`, the
Stage 13 judge. Files: `eval/results/stage15/normal/`.

**What the validator should catch** (from the stage-14 rows, `eval/results/stage14/normal/rows_stage-14_rep*.jsonl`):
15 of 144 rows were judged wrong, all on the complex route. A support check can catch 11 of them: ot08 ×3 (claims to
have read the full PDF and invents section 4), ls06 ×3 (Reflexion listed as an RLHF paper), ls03 ×1 (InstructGPT
listed as PEFT), ms04 ×3 (an APA entry written by the model), ms01 rep3 (an IEEE entry without `format_citation`).
It cannot catch ms01 rep2 (incomplete) or lib05 ×3 (incomplete; a write request, which is not validated). ot08 is
not validated in a repeat where the agent called a write tool (seen in the smoke run: it saved the paper unasked).

**Where false alarms are likely:** co01–co06 (paraphrased explanations), ls01–ls05 (topic lists, especially ls02 and
ls04), ms02/ms03 (rounded counts).

**Expectation:** about 7–9 first-pass catches, about 5 fixed, 0–2 unnecessary abstentions.

**Metrics:** as defined in `eval/stage15_report.py` (outcome partition, wrong-answer rate, abstention rate, coverage,
selective accuracy, fixed, broken, justified and unnecessary abstentions, lost answers, b/c with an exact sign test,
the validator's first-check confusion matrix, cost, tokens, latency).

**Decision rule** (keep `REFLECTION=1` as the default only if all hold): summed answered_wrong falls; b > c;
unnecessary abstentions ≤ 3 of 144; summed correct falls by at most 3 of 144 (one case per repeat).
*Clarified after the code review and before any run:* the first version said "the correct mean drops by no more
than 0.02 (one case per repeat)", which contradicts itself (one case per repeat is 0.0208). An abstention never
counts as correct (the review found the fixed abstention judged correct on ot08 and pl08, whose references ask
the assistant to say what it cannot do). c also counts a correct first draft whose retry ended in an error, a
budget stop or the per-request limit. `eval/stage15_report.py` evaluates the rule. The validator
prompt and model are fixed now; any change after seeing the results means re-running the on arm, reported as tuned.

**Development history before this file:** the validator prompt was revised twice and its model changed from
`gpt-4.1-mini` to `gpt-4.1` after live unit tests written for this stage (an invented section, a supported author
answer, an off-topic paper in an RLHF list; hand-written, not test-set rows) and one smoke run of four test-set cases
(ot08, ls06, ms04, co01; `eval/results/stage15/smoke/`, labelled as such). The smoke run's numbers are not results.
