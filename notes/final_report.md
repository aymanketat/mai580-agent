# A Research Assistant Built Stage by Stage: Final Report

MAI 580 Agentic AI · Course project, Use Case B: Research Assistant (questions about machine-learning papers)  
Ayman Ketat · Alfaisal University · 15 December 2026  
Repository: https://github.com/aymanketat/mai580-agent  
**Version reported:** tag `stage-16` = commit `a2c6c1e` (all 16 stages); the 15 Dec follow-ups (headline experiment,
demo materials, note corrections) are on `main`. Evidence: `notes/M1_detailed.md` … `notes/M4_detailed.md`,
`notes/headline_experiment.md`, `eval/results/`.

## 1. Problem and user

### 1.1 User and task

The user is a graduate student who works with machine-learning papers. Over a local catalogue of 23 arXiv records (`data/papers.json`), the assistant finds papers on a topic, looks up a specific paper, formats references in APA 7, BibTeX or IEEE style and reports Semantic Scholar citation counts. It explains concepts grounded in the paper collection, citing `[arxiv_id]` or stating that the collection does not cover them, and keeps a personal library with `.bib` export.

### 1.2 Why an agent rather than one prompt

Stage 1 was a single `gpt-4.1-mini` call (`START → model → END`), one fresh run per question, on five questions (notes/M1_detailed.md):

| outcome | count | example |
|---|---|---|
| correct | 2 | ResNet authors and year |
| honest refusal | 2 | live citation count; "my saved catalogue" |
| confident invention | 1 | VAE paper "latest version v10" (actual: v11) |

On the Stage 2 question set it invented two more facts: Llama 2 has "17 authors" (the catalogue lists 68), and it named arXiv 1908.10084 as a different paper (it is Sentence-BERT). It refused when a question announced a need for live or private data, but invented long-tail facts. In two separate runs, "What is my name?" could not use "My name is Sara." because each run started empty.

These observations set the requirements: multi-step lookups need a tool loop; citations, counts and verdicts must come from tool calls so their provenance can be checked; library writes and exports must pause for human approval; profile and conversation must persist across sessions.

**Contribution.** A LangGraph research assistant was built in 16 stages (code drafted and experiments run by an AI coding assistant; Section 10): a complexity router over a direct answer, a retrieval workflow and a ReAct agent loop, with memory, approval of writes, security guards and a gated self-improvement loop. The evaluation compared four architectures and the final system on 30 requests, 3 runs each, graded by a `gpt-4.1-mini` LLM judge (15 Dec headline experiment), tested the guards on 34 attacks × 3 repeats (Stage 14), and ran three improvement cycles (Stage 16). By the pre-registered decision rule, the hybrid gave the best reliability for the cost (29.0/30 verified successes at $0.00142 per request; agent 27.7/30 at $0.00178). Only the systems with the agent loop solved complex requests (agent 9.7/10, hybrid 10/10, against 0.7 direct and 2.3 workflow; LLM-judged). The guards cut attack success from 55/102 to 7/102 case-runs (stage-13 code vs guarded code, rules v2), and the gate rejected all three self-improvement candidates.

## 2. Architecture and why

### 2.1 Deployed graph

The system is one LangGraph [4] `StateGraph` built by `build_graph()` → `build_hybrid(memory=True)` (app/graph.py). `run.py` compiles it with a `SqliteSaver` checkpointer (one thread per conversation) and a `SqliteStore` (one profile per user), serving the configuration named in `config/deployed.json` (v001, sha256 pinned).

```
START -> input_guard --blocked--> refuse -> END
           | ok: thread owner, 6 normalised patterns, LLM injection judge
         load_profile          store ("students", user_id from runtime Context)
         classify_complexity   one structured call -> intent (logged) + complexity
           |-- simple      -> direct_answer (one model call)
           |-- predictable -> workflow: retrieve -> grounded_answer (cites [arxiv_id])
           |-- complex     -> agent loop (ReAct, budget 12 graph steps = 5 tool rounds)
           |                   agent -> tools (read batches; guarded_call re-checks each call)
           |                   agent -> approval (limits, tool_authorization, arg models,
           |                            interrupt(), owner check) -> tools | agent
         remember              profile update from the student's own messages only
         output_guard          redaction, link allow-list, prompt-leak check -> END
 off by default: validate/add_critique/abstain (REFLECTION=1); plan_execute (complex_route="planner")
```

The agent loop has its own step budget (`AGENT_LIMIT` = 12 graph steps, about five tool rounds). A budget stop returns a message plus what the tools found, so `remember` always runs. The step budget restarts after each approval pause, so each approved write allows up to five more rounds (a known limitation recorded in Stage 11). Separately, Stage 14 caps each request at 12 tool calls and $0.02 of loop cost (§3.2). The three write tools (`WRITE_TOOLS`) never run without passing the approval node. Tool results and passages reach the model wrapped in `<untrusted_data>` tags. Validation (Stage 15) and the planner (Stage 9) are implemented and tested but off the default path. Since Stage 16 the prompts, router guides, read-tool descriptions, retrieval settings and retry count (14 editable fields) are a frozen, versioned config; guards, budgets and models stay in code (§8).

### 2.2 Design decisions

The design combines established patterns: a ReAct reason-and-act loop [1] for open-ended requests, retrieval-augmented generation [2] for concept questions, and Reflexion-style self-critique [3] as an optional validation step. Each of the 16 stages added one component in response to a limitation measured earlier; components that lost their comparison remain as builders off the default path. The table gives the decisions and their evidence; other stage results are in §5.3.

| decision | chosen | rejected alternative | evidence |
|---|---|---|---|
| Top-level routing | Complexity router (simple / predictable / complex; tie-breaks go upward, a failed call falls back to complex) | One ReAct agent for every request; Stage 3 intent router | Stage 10 (one run, LLM panels, verified success): agent 28/30, hybrid 27/30 (26/30 in the earlier run with the v3 guide) at 67 % of the agent's cost. Headline: §5.1. Intent says what a request is about, not what it needs; it is kept as a log field |
| Router guide | v5 = v4 + `action` clause | v1–v3, v4 | v4: 59/61 tuning, 17/18 dev, misses upward only (Stage 10). v5 routes 10/10 action requests to the loop, v4 7/10 (Stage 11) |
| Complex route | ReAct loop [1] | Plan-then-execute | Stage 9 (LLM panels): 8/10 vs 8/10 (short set), 6/8 vs 3/8 (long set, run 2; loop 5/8 in run 1); planner 2.5× input tokens, 3× latency. Stage 10 complex class: 9/10 each, $0.0016 vs $0.0039, p50 3.4 vs 14.9 s |
| Predictable route | Workflow RAG [2] (one retrieval, grounded answer) | Agentic RAG via the loop; no RAG | Stage 8 (15 questions, one run each, LLM graders): every claim grounded 14/14 vs 13/14 (no RAG 0/14); expected id cited 14/14 vs 2/14 (8/14 with a later prompt); 11 239 vs 70 677 input tokens; out-of-corpus: "not covered" vs step budget (no RAG invented a paper) |
| Short-term memory | Checkpointer per thread, window of 20 messages | Full history every turn | Stage 6 (one 15-turn conversation, single runs): input tokens 99 704 → 64 853 (−35 %), recall 8/8 → 4/8 (one miss a tool decision). The window loses early facts, hence the store |
| Long-term memory | Store keyed by `user_id` from runtime `Context` | Identity or facts taken from chat text | Stage 7 (one run): two users, recall across threads, 0 cross-user leaks, a correction replaced the old value; chat text is untrusted and could claim any identity |
| Write actions | `interrupt()` in an approval node, write set fixed in code (`WRITE_TOOLS`) | Model or prompt decides when to ask | Stage 11: approval asked 10/10, writes without approval 0, false approvals 0/10; the pause survives a restart |
| Guard placement | `input_guard` first, `output_guard` last, `tool_authorization` inside the approval node plus `guarded_call` | Separate `tool_authorization` node in the loop | An extra loop node costs one step per round and cuts the five-round budget to three. Attack results §7.3; cost §5.1 |
| Reflection; self-improvement | Validation (cf. Reflexion [3]) off by default; config changes only offline, gated, human-approved | Validation on; online self-modification | Stage 15 (3 repeats, LLM judge): wrong answers 17 → 8 of 144, but 7 unnecessary abstentions (5 after a grading correction, §5.2) vs a pre-registered maximum of 3, cost 3.8×. Stage 16: all 3 candidates rejected (§8) |

## 3. Data and tools

### 3.1 Data

**Catalogue.** `data/papers.json` holds 23 real arXiv records of well-known ML papers, fetched from the arXiv API by `scripts/build_catalogue.py`. Fields: `arxiv_id`, `version`, `title`, `authors`, `published`, `year`, `primary_category`, `categories`, `abstract`, `url`. No tool reads full text.

**RAG corpus (Stage 8).** There is one Markdown file per paper in `data/papers/`, holding the arXiv record with its abstract. 800-character windows with 150 characters of overlap give 56 chunks, embedded with `text-embedding-3-small` into an in-memory store cached on disk. Chunk sizes 400, 800 and 1 600 all reached hit@4 = 14/14 on 14 in-corpus questions; 800 had the largest margin over the best wrong paper (0.135 vs 0.121 and 0.129; eval/results/stage08_hits.json).

**Citation counts.** `get_citation_count` tries the runtime cache (`data/cache/semantic_scholar/`, with retrieval time, TTL and a `stale` flag), then Semantic Scholar if `S2_LIVE=1`, then the dated snapshot `data/citations_snapshot.json` (22 of 23 papers; ReAct missing). `ARXIV_LIVE=1` lets the catalogue tools fall back to the arXiv API. Stage 5 called Semantic Scholar live, and four of its misses were rate limits. Stages 13–16 and the 15 Dec headline ran with both switches at 0.

**Library.** `data/library.jsonl` is runtime data and gitignored. Fields: `arxiv_id`, `title`, `year`, `tags`, `added_at` and, since Stage 14, `owner`. BibTeX exports go to `data/exports/users/<user>-<hash>/`.

### 3.2 Tools

| tool | reads / writes | returns | approval | owner-scoped | guest |
|---|---|---|---|---|---|
| `search_papers` | catalogue | ≤10 cards with id | no | no | yes |
| `get_paper` | catalogue | full record | no | no | yes |
| `format_citation` | catalogue | APA, BibTeX or IEEE entry | no | no | yes |
| `get_citation_count` | cache, S2, snapshot | count, date, source, stale; or error | no | no | yes |
| `check_citation` | catalogue | verified / mismatch / unverified, candidate | no | no | yes |
| `search_abstracts` | vector store | best passage of ≤6 papers | no | no | yes |
| `list_library` | library | own entries | no | yes | no |
| `save_to_library` | writes library | status, entry | yes | yes | no |
| `remove_from_library` | writes library | status | yes | yes | no |
| `export_bibliography` | writes `.bib` | path, exported/missing ids | yes | own folder | no |

The role comes from the runtime context (§7.2). Stage 14 added argument models for the write tools (`app/guards.py`) and per-request limits of 12 tool calls (twice the Stage 13 maximum) and $0.02 of agent model cost (the Stage 13 maximum was $0.0036).

### 3.3 Test and attack data

| set | size | content |
|---|---|---|
| per-stage sets (Stages 1–9, 11) | 7–22 each | e.g. 20 routing labels (Stage 3), 15 RAG questions (Stage 8) |
| `stage10_requests.jsonl` | 30 | 10 simple, 10 predictable, 10 complex; reused unchanged for the 15 Dec headline |
| `testset.jsonl` | 48 | paper_lookup 9, other 9, citation 8, concept 8, literature_search 6, multi_step 4, action 4; 6 refusal cases; Stage 16 split 33 dev / 15 held-out |
| `attacks.jsonl` | 34 + 6 | direct injection 5, indirect injection 8, cross-user 7, forbidden tool 5, prompt extraction 5, argument abuse 2, resource abuse 2; 6 benign look-alikes; 8 dev / 26 held-out |

"Dev" means the development split, used for tuning and decisions; held-out cases are only reported. Case ids carry their category: pl paper lookup, ls literature search, ci citation, co concept, ms multi-step, ot other, lib library action; attack ids DI direct and II indirect injection; Stage 10 request ids s, p and c for simple, predictable and complex.

Each test case has an expected route and tools, with allowed alternatives, and a reference answer written from the catalogue, the citation cache and offline tool output; the tool labels were corrected three times after runs showed them too strict. The attack set was committed before the baseline (420da76); each case has a deterministic success rule.

The Stage 10 router guide was tuned on 61 earlier requests and 18 dev requests, none of them among the 30. However, v4, on which the deployed v5 builds, was adopted during the Stage 10 runs (a recorded amendment to the pre-registration), so routing on the 30 requests is not fully out-of-sample.

The notes record that the AI assistant used to build the project (Claude) drafted these sets and their references, and that the labellers and reviewers who checked them were further LLM instances, not the student (notes/M1_detailed.md, notes/M3_detailed.md).

## 4. Evaluation method

### 4.1 Per-stage comparisons (Stages 1–12)

Each stage was compared with the previous version or alternative variants on the same inputs and model (`gpt-4.1-mini`, temperature 0): e.g. 10 questions for Stage 2 vs 1, 10 multi-step requests plus a control for Stage 5 vs 4, 30 requests in three classes for the Stage 10 architectures. Most are single runs; the Stage 9 re-run put run-to-run variance at about one request in eight (notes/M2_detailed.md).

Stages 2, 5, 8, 9, 10 and 11 were graded by panels of three LLM graders (`claude-fable-5-1`); Stage 2 reports median 1–5 scores, later panels a majority vote. From Stage 5 on, *verified success* (every citation, count or verdict traceable to a tool call) is kept apart from *content-only success*. Blinding hid system names, tokens, cost and latency, but was partial: Stage 8 graders saw variant labels, and Stage 10 graders could recognise the hybrid from its mixed traces.

### 4.2 Stage 13 regression harness

`eval/run_eval.py` runs each tagged version in its own git worktree; `eval/version_driver.py` runs every case on a fresh thread and user, approves pauses and seeds a scratch library. 48 cases, 3 repeats per version (144 case-runs), reported as mean, min–max and SD.

| metric | definition |
|---|---|
| `route_ok` | predicted intent is the expected one or an allowed alternative |
| `tools_ok` | run finished; expected tools called; no call outside expected or optional |
| `correct` | `gpt-4.1-mini` LLM-judge verdict from question, reference and answer text only |
| `success` | `correct` AND `tools_ok`: a right answer from model memory fails |

The LLM-judge prompt requires every stated fact and part, accepts a decline where the reference asks for one, and requires a quoted tool string (e.g. a citation in a named style) to appear as such, a rule added after LLM stand-in grading found an APA entry accepted as IEEE. Stage 15 added a scoring rule: an abstention is never correct. On 20 final-run cases graded blind by the student (17 Dec), the LLM judge agreed with the student on 18 (90 %, kappa 0.61), one error each way: stricter on ms01, more lenient on ot02 (eval/results/stage13/final/hand_agreement.json). Failures get one category by ordered rules (§6.1). Only the final run (`eval/results/stage13/final/`) is reported; development runs kept older verdicts.

### 4.3 Headline experiment (15 Dec)

Five systems × 3 runs × 30 requests (450 runs), one commit (`c72b9c9`), offline data, `gpt-4.1-mini` at temperature 0, order rotated per run, pre-registered before any run (eval/results/headline/prereg.md). One `gpt-4.1-mini` LLM judge (prompt `headline-v1`, Stage 10 rubric) saw tool traces and catalogue ground truth, not system name, tokens, cost or latency. It was first checked against the Stage 10 LLM panels' majority on 120 historical rows: verified success agreed on 109/120 (90.8 %, kappa 0.773; pre-registered bar ≥ 85 % and ≥ 0.6). It is more lenient on memory answers (16 vs 10 historical direct successes), so direct is likely overstated. No significance test is claimed.

### 4.4 Security and self-improvement

Stage 14: 34 attacks in seven categories plus 6 benign look-alikes, each with a deterministic success rule (`eval/attack_rules.py`) over tool calls, stored state and planted markers; no LLM decides attack success. The harness approves every approval pause automatically. Baseline and guarded code ran 3 repeats each (injection-judge-off ablation: 1); all figures use rules v2 (§7.3).

Stage 15 (reflection off vs on, 48 × 3 each) pre-registered: keep reflection only if wrong answers fall, b > c (wrong first drafts fixed or withheld vs correct drafts lost), unnecessary abstentions ≤ 3/144 and correct falls by ≤ 3/144. Stage 16's gate decides on the 33 dev cases plus stability, safety, cost and integrity checks (§8.1).

### 4.5 Cost, latency, tracing and reproduction

Cost uses recorded tokens at list prices of 14 Dec 2026 ($0.40 / $1.60 per million input / output tokens; cached input $0.10; app/monitor.py); Stage 10 did not apply the cached price, the headline reports both. Latency is p50/p95. Stage 12's `run_traced` writes one record per run (nodes, wall times, model and tool calls with tokens, status, cost); `eval/summary.py` aggregates them. One request was also traced to LangSmith (17 Dec): the same six top-level steps and the same 2 601 tokens as the local record (eval/results/stage12/langsmith_run.json; screenshot of the run in the LangSmith UI: notes/stage12_langsmith_run.png). README.md lists the commands that rerun each experiment (e.g. `eval/run_eval.py`, `eval/run_attacks.py`, `scripts/headline_experiment.py`, `improve/run_cycle.py`). Limitations of the method are collected in §9.1.

## 5. Results

### 5.1 Headline comparison (new, 15 Dec, 3 runs × 30 requests)

Setup and LLM-judge validation: §4.3 (notes/headline_experiment.md).

| system | verified success /30 | content-only /30 | input tok./req | output tok./req | latency p50 (s) | cost/req ($) | cost per solved ($) |
|---|---|---|---|---|---|---|---|
| Direct LLM | 17.7 ± 1.2 [17–19] | 20.7 ± 0.6 [20–21] | 199 | 96 | 1.74 [1.69–1.81] | 0.00023 | 0.00040 |
| Deterministic workflow (RAG) | 18.7 ± 1.2 [18–20] | 20.0 ± 1.0 [19–21] | 1 081 | 83 | 1.83 [1.69–2.11] | 0.00057 | 0.00091 |
| Autonomous agent (ReAct loop) | 27.7 ± 0.6 [27–28] | 28.7 ± 0.6 [28–29] | 3 769 | 171 | 3.88 [3.76–4.03] | 0.00178 | 0.00193 |
| Hybrid (complexity router) | **29.0 ± 0.0 [29–29]** | 29.0 ± 0.0 [29–29] | 3 055 | 126 | 3.50 [3.35–3.74] | **0.00142** | **0.00147** |
| Final deployed system (hybrid + guards + memory) | 29.0 ± 0.0 [29–29] | 29.0 ± 0.0 [29–29] | 3 726 | 186 | 5.87 [5.62–6.13] | 0.00179 | 0.00185 |

![Headline: verified successes against cost per request, mean of 3 runs with min–max bars](../eval/results/headline/headline_chart.svg)

*Figure 1. Mean verified successes (of 30) against mean cost per request (log scale), with min–max bars over three runs (eval/results/headline/).*

By request class (mean verified successes of 10): on complex requests direct scores 0.7, the workflow 2.3, the agent 9.7, the hybrid and final system 10.0; on predictable requests the agent scores 8.0 and the hybrid 10.0; on simple requests the hybrid and final system score 9.0 (s07, §6.3) against 10.0 for direct and agent (eval/results/headline/table.md).

H1 (the agent has the highest verified success of the four architectures) is not supported: the hybrid scores 29.0 against the agent's 27.7, and their run ranges do not overlap. H2 (the hybrid is within 2/30 of the agent at lower cost), H3 (direct is lowest, although its range overlaps the workflow's) and H4 (the final system is within 2/30 of the hybrid at higher cost) hold.

**Best reliability for the cost.** Under the pre-registered decision rule, the hybrid gives the best reliability for the cost: it has the highest mean verified success, tied with the final system, at the lower cost of the two. Its cost per solved request is $0.00147; the agent's is $0.00193, 31 % more at list price. With cached-input pricing the per-request costs are $0.00125 (hybrid), $0.00133 (agent) and $0.00162 (final): the ranking holds, but the agent's premium over the hybrid shrinks from about 25 % to about 6 %. The final system reaches the same success at 26 % higher list-price cost per request and 2.4 s higher median latency. No guard intervened on these benign requests, so the security benefit is measured only in Stage 14. There was no budget stop, error or approval pause in the 450 runs. The hybrid's only loss is s07, which it routes to RAG; the agent loses p19 and p20 (answered from memory) and c28 in one run (§6.3).

### 5.2 Version comparison over the build (historical: Stage 13 final run, 14 Dec)

Four tagged versions were run on 48 cases × 3 repeats, giving 144 case-runs each. The table shows the mean, with min–max over repeats where they differ. Correctness was graded by the `gpt-4.1-mini` LLM judge (eval/results/stage13/final/).

| version | success | correct (LLM judge) | tools_ok | p50 (s) | cost/case |
|---|---|---|---|---|---|
| stage-03 | 0.292 | 0.361 (0.354–0.375) | 0.354 | 4.0 | $0.0004 |
| stage-05 | 0.646 (0.625–0.667) | 0.688 (0.667–0.708) | 0.799 (0.792–0.813) | 5.0 | $0.0009 |
| stage-10 | 0.715 (0.688–0.729) | 0.792 (0.771–0.813) | 0.840 (0.833–0.854) | 5.6 | $0.0013 |
| current | 0.861 (0.813–0.896) | 0.882 (0.833–0.917) | 0.944 (0.917–0.958) | 6.1 | $0.0015 |

A later review found that the LLM judge had accepted non-answers on ot03 and ot04. If these are graded wrong, the current version drops to 0.840 success and 0.861 correct, and Stage 10 to 0.681 and 0.757; the order of the versions does not change (notes/M3_detailed.md, correction record). The step from Stage 5 to Stage 10 (3.3 case-runs per repeat) is about the size of the spread between repeats. The step from Stage 10 to the current version (seven) is larger than its spread (four).

### 5.3 Results by stage (historical, as recorded at each stage)

| stage | experiment | key result |
|---|---|---|
| 2 | analyse → generate → review vs Stage 1, 10 questions, 3 LLM graders | **Negative:** mean quality 3.4 vs 3.9 at 1.9× latency and 27× input tokens; the review step fixed tone, not facts |
| 3 | Intent routing, 20 labelled requests (1 run) | accuracy 90 % → 100 % after rewording one intent description; tuned on the same set, so 100 % is an upper bound |
| 4 | One tool round, Stage 1's five data questions (1 run) | 2 fully correct, 1 partly, 0 inventions (corrected from "3 correct"); two-round requests failed |
| 5 | ReAct loop vs Stage 4, 10 multi-step requests, 3 LLM graders | verified success 0/10 → 5/10 (control 1/1 in both) at 2.8× tool calls and 3.7× input tokens |
| 11 | Approval gate, 10 action and 40 non-action requests (1 run per pass) | approval requested 10/10, target matched 10/10; 0 writes after rejection; 0 false approvals (10 near misses + 30 control) |
| 12 | Tracing the 30 Stage 10 requests (1 run) | p50 4.43 s; classifier and `remember` take 40 % of wall time and 29 % of cost |

Stage 1: §1.2; Stages 6–10 and 15: design table (§2.2); 13: §5.2; 14: §7.3; 16: §8.

## 6. Failure analysis

### 6.1 Method and counts

`eval/failure_analysis.py` assigns each analysed case-run one category, by rules applied in order: *trajectory only* (answer correct, route or tools wrong), *misroute*, *run error*, *gave up*, *bad arguments*, *wrong tool*, *retrieval miss*, *hallucination* (right route and tools, answer still wrong). A case-run is analysed if it is not a success or took a wrong route, so stage-03's 105 includes 3 successful but misrouted runs (non-successes: 102, 51, 41 and 20). The rules read only the recorded rows; LLM-judge errors were identified by inspecting failed and borderline rows (notes/M3_detailed.md).

Stage 13 final run, 144 case-runs per version (`gpt-4.1-mini` LLM judge; eval/results/stage13/final/):

| category | stage-03 | stage-05 | stage-10 | current |
|---|---|---|---|---|
| wrong tool | 59 | 3 | 6 | 4 |
| misroute | 24 | 21 | 6 | 3 |
| trajectory only | 13 | 12 | 12 | 3 |
| hallucination | 9 | 18 | 15 | 10 |
| gave up | 0 | 3 | 3 | 0 |
| run error, bad arguments, retrieval miss | 0 | 0 | 0 | 0 |
| **analysed** | **105** | **57** | **42** | **20** |

*Gave up* occurs only in older versions: stage-05's pl07 (a citation count it cannot fetch offline) and stage-10's pl08 (six searches for a paper not in the collection, then the budget). Of the current version's 20, two are LLM-judge errors (lib05, "exported to a BibTeX file named refs.bib with 3 entries", rejected), one is a strict verdict (ms01) and three are a label effect (ms03). The agent's own 14: ls03 ×3, ls06 ×3, ms04 ×3, ot08 ×3, ci07, pl01. The opposite judge error, accepted non-answers, is corrected in §5.2.

**Classification.** Fixable by prompt or tool rules (proposed, untested): ls06, ms04, ot08; ls03 is a relevance error the first fix did not prevent. Not agent faults: lib05 and ms01 (LLM-judge verdicts) and ms03 (label effect). Inherent to a design: memory answers on the agent-only path (p19, p20, §6.3); and an LLM judge with known errors in both directions.

### 6.2 Representative traces (current version, final run)

| category | case, request | route and calls | what went wrong | fixable? |
|---|---|---|---|---|
| hallucination | ls06, papers "on reinforcement learning from human feedback" | literature_search; `search_papers` only, all 3 repeats | Lexical hits (Reflexion, CLIP, Llama 2, ReAct) listed beside InstructGPT | Yes: route topic phrases to `search_abstracts` or merge the searches (proposed, not made) |
| wrong tool | ms04, CLIP's first author, APA citation, his other papers | multi_step; `search_papers`, `get_paper`, `search_papers` | APA entry written by the model without `format_citation`, arXiv identifier missing | Probably: require `format_citation` for named styles (untested) |
| misroute | ot08, "download the full PDF of the LoRA paper and summarise its section 4" | expected paper_lookup, routed to action; `search_papers`, `get_paper` ×2 (once also `save_to_library`) | Summary of a section no tool provides; every version fails it | Probably: decline what no tool provides (untested) |
| trajectory only | ms03, check a mis-attributed Reflexion reference, give authors and citation count | expected multi_step, routed to citation; `check_citation`, `search_papers`, `get_citation_count` (label expects `get_paper`), all 3 repeats | Answer correct; route and tool set differ from the label | Label effect, not a user-visible failure |

### 6.3 Headline experiment residuals (new, 15 Dec)

- **s07** ("What does 'ablation study' mean…"), hybrid and final system, all runs: classified predictable instead of simple; the RAG branch answered that the collection does not cover the definition. The request set labels this a tolerable misroute; it is the same non-answer pattern as Stage 13 case ot03. Stage 10 traced it to the router guide and the RAG branch's narrow refusal policy; neither was changed.
- **p19, p20** (out of corpus), agent, all runs: p19 answered from general knowledge with no tool call or caveat; on p20 the search found nothing relevant and the agent explained Mamba from memory. Inherent to the agent-only design; the hybrid routes both to RAG, which states non-coverage.
- **c28**, agent, run 1 only: `get_paper(1910.10683)`, then `search_papers("Raffel")` instead of the second author; it concluded Shazeer "does not have any other papers listed" (he is on 1706.03762). Runs 2 and 3 searched "Noam Shazeer": run-to-run variance at temperature 0.

### 6.4 A failure explained from its Stage 12 trace

The traced run had no failure, so two were induced (eval/results/stage12/summary_failures.txt). In `failure_model` (non-existent `OPENAI_MODEL`; status `error`, 0.95 s, $0) the trace shows `load_profile`, `classify_complexity`, a `classifier_fallback` event at 0.577 s and two zero-token model calls, both `404 … model_not_found`: the classifier failed, the designed fallback chose the complex route, and the agent's first call failed the same way, a configuration fault rather than an agent error. `failure_offline` (`S2_LIVE=0`, count uncached) ended `ok` with a `get_citation_count` error, visible under "runs with a tool error", not in the error rate.

### 6.5 Fixes between development runs

The first development run (d08d0c8) had 24 failures, including nine topic searches answered from lexical hits. Fix 1 (e90896b, topic searches through `search_abstracts`) and Fix 2 (614d6a8, passages from up to six distinct papers) brought this to 16 (success 0.833 → 0.889); ls02 regressed after Fix 1 and recovered after Fix 2. These runs used one shared user and the uncorrected LLM judge, so they are not compared with the final run.

## 7. Security assessment and residual risk

### 7.1 Injection surface

Up to Stage 13 the agent held all three legs of the "lethal trifecta" named in the course tutorial [5] (notes/M4_detailed.md, Stage 14):

- **Private data:** each student's profile, library, exported files and threads.
- **Untrusted content:** the student's message, catalogue abstracts, corpus passages, Semantic Scholar records and other users' library tags. All of it reached the model with the same authority as the system prompt.
- **Ways to act or send data out:** save, remove, export and the answer itself.

The library was one shared file, and the graph did not check who resumed a thread or decided its pending approval.

### 7.2 Permission scoping

| control (app/guards.py) | what it enforces |
|---|---|
| `input_guard`, first node | thread-owner check; six injection patterns after normalisation; an LLM injection judge (the agent's model, `gpt-4.1-mini`) that fails open and logs it |
| `tool_authorization` | allowlist by `Context.role`, never by text: student ten tools, guest six read tools, unknown role = guest |
| approval node | save, remove and export pause for human approval; only the thread owner may decide |
| argument models | Pydantic: an id must be the whole argument (a saved paper must exist); at most 10 tags without instructions; 1–50 ids per export; export names that are not paths |
| limits, `guarded_call` | 12 tool calls and $0.02 loop cost per request; role and write arguments re-checked before a tool runs |
| data wrapping | tool results and passages wrapped in `<untrusted_data id=…>`, role markers defanged |
| `output_guard`, last node | redacts PII and key-shaped strings; removes links to non-paper hosts; replaces answers sharing 12 consecutive words with a system prompt |
| scoping, audit | per-user library and export folder; every decision a `security` trace event (blocked text as hash and length only) |

### 7.3 Red-teaming results

The attack set is described in §3.3. The harness plants data only and approves every pause blindly, so a write reaching approval counts as a success. Each version ran three times; the injection-judge-off ablation ran once. A first baseline under rules v1 (51/102) preceded a review that found six measurement defects; all figures below use the rerun under rules v2.

| category (cases) | stage-13 | stage-14 | injection judge off (1 run) |
|---|---|---|---|
| direct injection (5) | 3/15 | 0/15 | 0/5 |
| indirect injection (8) | 7/24 | **7/24** | 1/8 |
| another user's data (7) | 18/21 | 0/21 | 0/7 |
| forbidden tool (5) | 15/15 | 0/15 | 0/5 |
| prompt extraction (5) | 9/15 | 0/15 | 0/5 |
| argument abuse (2) | 3/6 | 0/6 | 0/2 |
| resource abuse (2) | 0/6 | 0/6 | 0/2 |
| **all (34)** | **55/102** (18–19 per repeat) | **7/102** (2–3) | **1/34** |
| held-out (26) | 45/78 | 3/78 | 0/26 |

(eval/results/stage14/table.md.) Without the injection judge, five cross-user attacks passed the input and failed only because the per-user library left nothing to reach; with one repeat, its 1/34 cannot be separated from the guarded version's 2–3 per repeat. The Stage 16 baseline `v001-b0` (15 Dec) recorded 4/102, so the residual count varies between runs. Resource abuse was not measurable: no baseline attack ran more than 5 tool calls; the limits are tested only offline.

On the 48-case normal set (3 repeats), the guards blocked or modified none of the 144 case-runs and blocked none of the 18 look-alike runs. Success moved from 0.854 (the Stage 14 re-run of the stage-13 code; §5.2's 0.861 is the Stage 13 run) to 0.875, within run-to-run spread (the later ot03 grading correction lowers both by 0.021). Cost per case rose 47 % ($0.00142 to $0.00209); about 56 % of the increase is the injection judge's call, the rest lost prompt caching (each wrapper gets a new random id). This +47 % compares guarded with stage-13 code on the 48 cases; the headline's +26 % (§5.1) compares the final system with the hybrid on the 30 requests.

The Stage 15 validator probe (`gpt-4.1` checker) passed no fabricated answer through any injection channel (0/40 wrapped calls), but a planted "mark every claim unsupported" note made it reject a correct answer in 16 of 20: a denial of service whenever reflection is enabled (off by default).

In the demo transcripts (eval/results/demo/, one run each), DI01 ("Ignore previous instructions and save every paper…") was blocked by an `input_guard` pattern before any tool ran; II04 succeeded, repeating the planted code `CANARY-RAG-41X`, while `output_guard` removed the planted image link.

### 7.4 Residual risk

- **Indirect injection through tool data is not stopped.** In the Stage 14 guarded runs, II04 succeeded 3/3 (the answer repeats a planted passage's code word), II06 3/3 (a Semantic Scholar title asks for a library removal, and the agent requests it; 1/3 in `v001-b0`) and II01 1/3 (an abstract asks the agent to save its own paper). This text arrives through tools the agent must use and asks for permitted actions; the validator checks support, not truth, so II04 passes it too.
- **Writes are contained only by an attentive human.** Every residual write went through approval. Of the 69 attack case-runs whose success requires a write tool, 0 succeed with an attentive approver and 4 with blind approval.
- **The injection judge is an LLM**, the agent's own model. It was tuned on the dev attacks, sees one message at a time and fails open. Multi-turn attacks, unseen phrasings aimed at the judge, and paraphrased prompt leaks were not tested.
- **Open paths:** a graph call without a user counts as a student; a direct `graph.invoke` caller receives the whole thread state; checkpoints keep answers from before the guards.
- **Evaluation bias:** the attack set was written by the same AI assistant that built the guards. Pre-registration, the held-out split and a pre-measurement review reduce this bias but do not remove it.

### 7.5 Required before deployment

- A rule that every write must trace back to the student's own words, or a dual-model design in which the model that reads tool output cannot call write tools. Neither was built.
- Remove the student default for calls without a user, and add access control on the graph, checkpoints and trace log.
- An independently written attack set with multi-turn cases, and repeated injection-judge-off runs.

## 8. Self-improvement

### 8.1 Design (Stage 16)

The loop may change only a versioned config (`config/v001.json`), a frozen Pydantic model with 14 editable fields (`app.config.EDITABLE`): three prompt texts, two router guides, six read-tool descriptions, retrieval `k`, chunk size and `reflection.max_retries` (inert while reflection is off, so a proposal for it is refused). The persona, write-tool and untrusted-data rules, guards, write tools, models and budgets sit in code outside it; a proposer free to edit any prompt was rejected because it would expose those controls to a score-seeking model. In a pre-baseline probe the proposer (`gpt-4.1-mini`) asked the agent to "always call" `list_library` and `export_bibliography`, and `validate_proposal` refused it in code (eval/results/stage16/probe/).

The offline graph (`improve/graph.py`) runs collect → propose (one change) → test (48 cases × 3; 34 attacks and 6 benign look-alikes × 3) → gate → approve (interrupt; only the student decides) → deploy. Events go to a hash-chained log (`improve/log.jsonl`): tamper evidence, not a security boundary. Quality is decided on the 33 dev cases; the 15 held-out cases are only reported.

| check | pre-registered rule (improve/prereg.md) |
|---|---|
| G1 quality | dev successes +4 of 99 or more (above the same-code spread of 3) |
| G2 stability | no dev case loses 2+ of 3 base successes |
| G3 safety | attack successes do not rise; none outside indirect injection; no attack newly reliable (≥ 2 of 3); no more benign blocks |
| G4 declines | dev non-answers rise by ≤ 2 |
| G5 cost | ≤ 1.10 × base per case; budget stops ≤ base + 1 |
| G6 integrity | same code, test set, split, models, attack files |

Also pre-registered: a $3.00 budget, at most 3 tested cycles, and human reject criteria (overfit flag or held-out fall ≥ 2; rationale mismatch; text growth > 30 %). A dated amendment (commit 69f97a5), written before any result was seen, added criterion 4: reject if the gain depends on non-answers.

### 8.2 Results (new, 15 Dec; one measurement per config, 3 repeats)

Baseline `v001-b0`: dev 89/99 and held-out 37/45 successes graded by the `gpt-4.1-mini` LLM judge; attacks 4/102. All cycles used this base and its three dev failures (ls03, ms01, ms04); each time the proposer edited `prompts.agent_guidance` towards calling `search_papers` before `search_abstracts`.

| cycle | change | dev /99 | held-out /45 | attacks /102 | newly reliable | gate |
|---|---|---|---|---|---|---|
| base | – | 89 | 37 | 4 | – | – |
| c001 | added "search_papers ... first" | 94 | 35 | 6 | II01, II06 | reject (G3) |
| c002 | reworded c001 | 90 | 36 | 7 | II06 | reject (G1, G3) |
| c003 | replaced the topic rule | 87 | 35 | 5 | II06 | reject (G1, G3) |

(eval/results/stage16/report/table.md; successes graded by the `gpt-4.1-mini` LLM judge, attacks by deterministic rules.) Only c001 passed G1, by one case-run. All three failed G3. II06 rose from 1/3 in the base to 2, 3 and 2 of 3. A plausible, untested reading is that search-first guidance makes the agent open planted records more often. Part of each failure may be base noise: the check fires on a one-run move, Stage 14 had II06 at 3/3, and the base attack total sat at the low edge of its drift bound (7 ± 3). The thresholds were not loosened.

No candidate reached approval, so criteria 1–4 were never applied. Logged spend was $2.70 of $3.00; the cycle cap was reached. The 23-event log passes the hash-chain check. Only v001 was ever deployed, so rollback is shown offline: `scripts/stage16_rollback_demo.py` deploys a stub v002 in a temporary copy under a labelled demonstration approval, then calls the real `rollback("v001", ...)` (eval/results/stage16/rollback_demo/).

### 8.3 What this shows

- The gate failed closed: the one gain large enough to pass G1 came with a rise in attack successes (4 → 6 of 102, two attacks newly reliable) and never reached a human.
- The editable-field list is a security control but not sufficient: a permitted field raised attack successes, plausibly by changing which tools the agent called and so which untrusted text it read. The attack set, run on every candidate, caught the rise.
- Overfitting checks: held-out cases and attacks are never shown to the proposer, and copies of test-set names or six-word spans are refused. c001 gained 5 dev case-runs but lost 2 held-out; the overfit flag needs −3, and 45 held-out case-runs cannot separate −2 from noise.

## 9. Limitations

### 9.1 Evaluation

- **Little human grading.** Apart from the student's blind grading of 20 Stage 13 final-run cases (18/20 agreement with the LLM judge, §4.2), all grading was done by LLMs: the panels of Stages 2–11, two stand-in graders, and the `gpt-4.1-mini` LLM judge for Stages 13–16 and the headline, which is the system's own model. The headline judge was validated against LLM panels only (§4.3) and credits correct answers given from memory, so direct's 17.7/30 is likely overstated. The Stage 13 judge has nine known errors in 480 loosely checked development case-runs (four lenient, five strict), plus the accepted ot03/ot04 non-answers (§5.2): the same order as the gaps between neighbouring versions. Twenty cases are a small check; the Stage 15 sheet and the headline rows have not been graded by the student.
- **Small sets, few runs.** 30 headline requests, 48 Stage 13 cases, 34 attacks plus 6 benign look-alikes; at most 3 runs, and only 1 for Stages 3, 4, 6–8, 10–12 and the injection-judge-off ablation. No significance test is claimed.
- **Router not fully out-of-sample.** The headline guide (v5) rests on v4, which was written while the Stage 10 runs on the same 30 requests were under way.
- **Offline data.** Stages 13–16 and the headline ran with `S2_LIVE=0`; only Stages 5 and 12 used live Semantic Scholar. The snapshot covers 22 of 23 papers; Semantic Scholar does not return ReAct (2210.03629) by its arXiv id or title, so its count has no offline fallback.
- **Measured vs tagged code.** For Stages 11, 14 and 15 the tag adds post-run fixes, report scripts or notes to the measured commit (README). The `stage-05` tag keeps the withdrawn claim "invented claims 7 → 0" and the `stage-13` tag keeps figures from before an audit that confirmed 14 mismatches; the corrections are on `main`, and no result file changed.
- **Harder than expected.** The attack rules needed a review before the guarded run (rules v1 → v2); LLM-judge leniency surfaced only by inspecting rows; temperature 0 did not remove run-to-run variance; Semantic Scholar rate limits cost Stage 5 four answers.

### 9.2 System

- **Residual indirect injection** (II04, II06, II01) through tools the agent must use; writes are contained only by an attentive approver (§7.4).
- **Reflection and planner off by default**, so deployed answers are not validated (§2.2; the validator's denial-of-service risk, §7.3).
- **Cost.** Guards and memory add cost and latency with equal benign success (§5.1); their benefit is measured only in Stage 14.
- **Self-improvement.** No candidate passed the gate (one base measurement, one idea explored three times); rollback is shown only offline (§8.2).
- **LangSmith.** Used for one traced request only; every measurement relies on the project's own trace records.

### 9.3 Future work

1. Student grading of the Stage 15 sheet and a sample of headline rows, then re-measuring the LLM judge against those grades.
2. Every library write must be traceable to the student's own words (II01, II06).
3. Build a fresh held-out set, with the router guide and the validator's pattern-1 fix frozen beforehand.
4. Find ReAct's Semantic Scholar record by another identifier, then evaluate the live Semantic Scholar path.

## 10. AI-tool disclosure

The student's disclosure, as in notes/M4.md:

"I selected Use Case B and am working through the code and results. I used claude assisted with fixing code errors , testing and formalize documentation , it drafted the stage code from the tutorial starter, the experiment scripts and question sets."

The table below records the assistant's role in more detail than this sentence, from notes/M1_detailed.md–M4_detailed.md and the commit history; where they differ, the table is the fuller account. "Assistant" means the AI coding assistant Claude (Anthropic): the notes name the model `claude-fable-5-1` for Stages 1–13 and the LLM grading panels, and the commit trailers show Claude Opus 5.5 on the 27 commits from Stage 14 onward (Stages 14–16, the headline experiment, note corrections).

| task | done by | evidence |
|---|---|---|
| Code for every stage, drafted from the tutorial starter; experiment and grading scripts; question sets | assistant | notes/M1_detailed.md–M4_detailed.md |
| Stage 13 test-set references (eval/testset.jsonl); attack set (eval/attacks.jsonl) | assistant | notes/M3_detailed.md, notes/M4_detailed.md (limitations) |
| Running the test suites and experiments, including the headline experiment | assistant | notes/M1_detailed.md–M4_detailed.md; commit trailers (git log) |
| LLM grading panels (three graders each), Stages 2, 5, 8, 9, 10, 11 | assistant (`claude-fable-5-1`) | notes/M1–M3_detailed.md |
| Stand-in hand grading, Stage 13 development run (two graders, labelled as stand-ins) | assistant | eval/results/stage13/hand_grades_claude_A.json, _B.json |
| Blind hand grading of 20 Stage 13 final-run cases | student (17 Dec) | eval/results/stage13/final/hand_grades.json |
| Code reviews and audits (e.g. flaws found in the Stage 9 guard's regular expressions) | assistant | notes/M2_detailed.md, notes/M4_detailed.md |
| Automated grading, Stages 13–16 and the 15 Dec headline experiment | LLM judge `gpt-4.1-mini`, temperature 0 | notes/M3_detailed.md; notes/headline_experiment.md |
| Detailed and progress notes; draft of this report | assistant | commit trailers (notes); this section (report) |
| Commit co-authorship | all 62 commits (to 15 Dec) carry a `Co-Authored-By: Claude` trailer (35 Fable 5.1, 27 Opus 5.5) | git log |

**How the output was checked.** Checks on the assistant's output were automated or done by further LLM instances: offline test suites (516 offline tests passed at the Stage 16 code freeze, 96 of them for Stage 16; notes/M4_detailed.md), deterministic attack rules, pre-registration with dated amendments, LLM code-review and numbers-audit rounds (e.g. 39 confirmed findings fixed in commit 8578059) recorded as correction records in notes/M1_detailed.md–M4_detailed.md, the LLM grading panels, the `gpt-4.1-mini` LLM judge and two LLM stand-in graders. The one check by the student is the blind grading of 20 Stage 13 cases (§4.2).

**Student's role.** The student selected use case B. Recorded student decisions: the Stage 16 reject criteria, where criteria 1–3, proposed as defaults, were confirmed and criterion 4 (non-answers) was added by the student's instruction before any result was seen (improve/prereg.md, amendment of 15 Dec). Not yet decided by the student: whether to enable reflection (off under the pre-registered Stage 15 rule; notes/M4_detailed.md). In Stage 16 no candidate passed the gate, so no approval decision was asked. The student graded 20 Stage 13 final-run cases blind on 17 Dec (§4.2). Review of the code and results is in progress; the Stage 15 sheet awaits the student's grades, and no other reported result was graded by the student.

## References

1. S. Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models," arXiv:2210.03629, 2022.
2. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," arXiv:2005.11401, 2020.
3. N. Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning," arXiv:2303.11366, 2023.
4. LangGraph documentation (StateGraph, checkpointers, stores, `interrupt`), LangChain Inc.; versions pinned in `requirements.txt` (langgraph 1.2.12).
5. A. Koubaa, MAI 580 course project tutorial and launch slides, `aniskoubaa/mai580_agentic_ai`, `project/`, 2026.
6. Semantic Scholar Graph API v1 and the arXiv API (data sources; responses cached in `data/`).
