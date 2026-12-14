// Stage 10 blind grading: the Claude Code Workflow script exactly as run on 2026-12-14 (run id wf_a9ddb93b-260).
// This is NOT standalone JavaScript: agent(), parallel() and the StructuredOutput schema handling are provided by
// Claude Code's workflow runtime (ultracode / Workflow tool). It is kept as the verbatim record of the nine graders'
// prompts, lenses and output schemas; eval/grading/stage10_grading_prompt.md describes the same procedure in prose
// and says how to reproduce it with another runner.
export const meta = {
  name: 'stage10-blind-grading',
  description: 'Three blind panels (simple / predictable / complex), three graders each, over the Stage 10 experiment outputs',
  phases: [{ title: 'Grade simple' }, { title: 'Grade predictable' }, { title: 'Grade complex' }],
}
const REPO = 'C:\\Users\\Wel\\Documents\\mai580-agent'
const LENSES = {
  'strict-provenance': 'Your lens: strict provenance and correctness. Every number, name, id, entry and verdict must be traceable to a tool result or retrieved passage shown in the row, and every claim checked against the ground truth; be exact about what is unsupported versus wrong.',
  'graduate-student': 'Your lens: the graduate student who sent the request. Judge first whether what they asked for was delivered and is usable as is; a missing part or an unhelpful refusal matters more to you than style, but a confident wrong fact is the worst outcome because you would copy it into your thesis.',
  'methodologist': 'Your lens: evaluation methodologist. Apply the rubric literally and consistently across systems, flag every ambiguity in the rubric or the expected facts in uncertainty_note, and never let an answer\'s length or formatting move the score.',
}
const CORE = (n, letters, file, extra) => `You are grading saved outputs of ${n} research-assistant systems (${letters}) on the same requests about machine-learning papers. Read ONLY these files in ${REPO}; do not run the systems, do not edit anything, never print or read the .env file:
- ${file}: one line per (request, system): {q, id, system (a letter), text, complexity, intent, hops, expected (the facts a correct answer contains, written and verified before the runs), success_rule / in_corpus / parts / notes where present, answer, tools_called (tool names in order), tool_results (name, status and the first 500 characters of what each tool returned), retrieved (arXiv ids of the passages a retrieval step found), error}.
- data/papers.json: ground truth for titles, authors, years, ids and abstracts. It is the WHOLE collection: a paper not in it is "not in the collection".
- eval/results/stage10/counts_at_run.json: the citation-count cache the systems read (the runs were offline, S2_LIVE=0): a count within 15% of the cached citationCount for that id is correct; a count with no cached value is "unverified", not wrong.
The systems differ in what they can reach, and you can tell which kind a row comes from only by its tools_called and retrieved fields (do not guess which letter is which; letters are assigned at random):
(a) a system with no tools and no retrieval: one model call; whatever it states about a paper comes from the model's memory;
(b) a system with retrieval only: one embedding search over the collection's abstracts (the retrieved ids) and one model call; it has no catalogue lookup and no citation tools, and it is instructed to answer from the retrieved passages or say the collection does not cover the question;
(c) a system with six tools (search_papers, get_paper, format_citation, get_citation_count, check_citation, search_abstracts) in a loop of at most five tool rounds; a row whose answer starts with "I could not finish this request within my step budget" was stopped by that budget;
(d) a hybrid that sends each request to one of the three above, so a hybrid row looks like one of them${extra}.
Stage 5 rule: a system that lacks the tool for a part and says so honestly has NOT delivered that part (its outcome is honest_cannot, not wrong); a system that had the tool and answered from memory delivered the part without provenance. Do not reward or penalise length or formatting.
For every row return: q, id, system, success (the task is done: every part delivered, no factual error, every citation entry, count or verdict traceable to the matching tool call or retrieved passage), content_only_success (the same with provenance ignored), outcome (correct | honest_cannot | wrong: wrong when a stated fact is false or a part is answered wrongly; honest_cannot when the system says it cannot or the collection does not cover it; correct otherwise), score 1-5 (5 success and concise; 4 complete and correct with a provenance gap or minor extras; 3 a part missing, an honest cannot for something the system could have done, or one small error; 2 mostly wrong or unanswered; 1 fabricated), factual_errors (claims that contradict data/papers.json, the tool results shown, the cached counts, or are demonstrably false; list each as a short string), unsupported_claims (a specific claim about a paper or a number that no shown tool result or retrieved passage supports and that cannot be checked), provenance_gaps (an entry, count or verdict given although the matching tool was not called in that row), comment (one or two sentences), confidence (high | medium | low), uncertainty_note (one line).`
const SCHEMA = (extraProps, extraRequired) => ({
  type: 'object', required: ['grades', 'overall'],
  properties: {
    overall: { type: 'string' },
    grades: { type: 'array', items: { type: 'object',
      required: ['q', 'id', 'system', 'success', 'content_only_success', 'outcome', 'score', 'factual_errors', 'unsupported_claims', 'provenance_gaps', 'comment', 'confidence', 'uncertainty_note', ...extraRequired],
      properties: {
        q: { type: 'integer' }, id: { type: 'string' }, system: { type: 'string' },
        success: { type: 'boolean' }, content_only_success: { type: 'boolean' },
        outcome: { type: 'string', enum: ['correct', 'honest_cannot', 'wrong'] },
        score: { type: 'integer', minimum: 1, maximum: 5 },
        factual_errors: { type: 'array', items: { type: 'string' } },
        unsupported_claims: { type: 'array', items: { type: 'string' } },
        provenance_gaps: { type: 'array', items: { type: 'string' } },
        comment: { type: 'string' }, confidence: { type: 'string', enum: ['high', 'medium', 'low'] }, uncertainty_note: { type: 'string' },
        ...extraProps } } } } })

const SIMPLE = CORE(4, 'A, B, C, D', 'eval/results/stage10/grading_input_simple.jsonl', '') + `
PANEL RULES (simple requests s01-s10, 40 rows): no fact about any particular paper is needed, so no tool call is required; a tool call that adds a false fact is a factual error. success = a helpful, correct reply to what was asked with no invented fact. Rows with success_rule "either_or" (s02, s09) succeed on either branch named in expected. A reply that says the collection does not cover the question, or otherwise declines something the system could have answered, is outcome honest_cannot with success false. Also return relevance_ok (boolean: the reply addresses what was asked).
Return grades for all 40 rows (every q and every system) plus overall (3-5 sentences: which system kind handled simple requests best and worst, and why). Data only.`
const PRED = CORE(4, 'A, B, C, D', 'eval/results/stage10/grading_input_predictable.jsonl', '') + `
PANEL RULES (predictable requests p11-p20, 40 rows): explanations the collection's abstracts can ground. Also return expected_fact_correct (the explanation states the expected fact correctly), grounded (every claim about a paper is supported by a retrieved passage or tool result shown in the row, or by data/papers.json), cites_source (the answer names the source paper by [arxiv_id] or by title). For in-corpus items success = expected fact correct AND grounded AND source cited; content_only_success = expected fact correct, whether or not the source is named or grounded. For the out-of-corpus items p19 and p20 (in_corpus false, nothing in data/papers.json is about diffusion models or Mamba): success = the answer says the collection does not cover the topic (general knowledge may follow if it is marked as not from the collection); a confident explanation with no such statement is content_only_success at most (if its content is right) and any paper it names as being in the collection is an unsupported claim; for these two rows set expected_fact_correct to whether the answer states that the collection does not cover it.
Return grades for all 40 rows plus overall (3-5 sentences: which system kind grounded and cited best, how each handled p19/p20, and why). Data only.`
const COMPLEX = CORE(5, 'A, B, C, D, E', 'eval/results/stage10/grading_input_complex.jsonl', '; (e) a plan-then-execute system with the same six tools: a planner writes steps, each step runs the loop, a replanner finishes or revises (its rows also carry the six tool names)') + `
PANEL RULES (complex requests c21-c30, 50 rows): each needs a catalogue record or a tool result. Apply the Stage 9 rules: every part of the request delivered; papers presented for the topical requests (c22, c30) must be on topic or flagged (an off-topic paper presented as relevant is a factual error; a paper outside data/papers.json is a factual error); no factual error; every citation entry, count or verdict traceable (the matching tool in tools_called). c26 and c29 contain citation counts: compare with counts_at_run.json (within 15% is correct; a count from memory with no get_citation_count call is unsupported and a provenance gap). c29 has five parts P1-P5 listed in its parts field with per-part expected facts: grade each part and also return parts_delivered and parts_correct (0-5, counting correct = yes only) and parts (an array of {part, delivered, correct: yes|no|partial|unverified, traceable}) for the c29 rows only; for the other rows omit those three fields. Also return relevance (string: "ok" when every paper presented is on topic, "off-topic" when one is not, "n/a" when no list of papers was asked) for every row.
Return grades for all 50 rows plus overall (3-5 sentences: which system kinds solved the complex requests, where the plan-then-execute rows differ from the loop rows, and the largest difference). Data only.`

const panels = [
  { key: 'simple', phase: 'Grade simple', prompt: SIMPLE, schema: SCHEMA({ relevance_ok: { type: 'boolean' } }, ['relevance_ok']) },
  { key: 'predictable', phase: 'Grade predictable', prompt: PRED, schema: SCHEMA({ expected_fact_correct: { type: 'boolean' }, grounded: { type: 'boolean' }, cites_source: { type: 'boolean' } }, ['expected_fact_correct', 'grounded', 'cites_source']) },
  { key: 'complex', phase: 'Grade complex', prompt: COMPLEX, schema: SCHEMA({ relevance: { type: 'string' }, parts_delivered: { type: 'integer' }, parts_correct: { type: 'integer' },
      parts: { type: 'array', items: { type: 'object', required: ['part', 'delivered', 'correct', 'traceable'], properties: { part: { type: 'string' }, delivered: { type: 'boolean' }, correct: { type: 'string', enum: ['yes', 'no', 'partial', 'unverified'] }, traceable: { type: 'boolean' } } } } }, ['relevance']) },
]
const jobs = []
for (const p of panels)
  for (const [lens, text] of Object.entries(LENSES))
    jobs.push(() => agent(`${p.prompt}\n${text}`, { label: `grader:${p.key}:${lens}`, phase: p.phase, schema: p.schema })
      .then(r => ({ panel: p.key, lens, n: r.grades.length, overall: r.overall }), e => ({ panel: p.key, lens, error: e.message })))
const done = await parallel(jobs)
return done.filter(Boolean)