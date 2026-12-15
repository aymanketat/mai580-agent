# M2 — Memory, knowledge and planning (Stages 6–10): detailed report

_Supporting evidence for the M2 progress note. Same conventions as `notes/M1_detailed.md`: per stage,
what was built, tests, experiment tables from recorded runs in `eval/results/`, reflection answers.
Use case B — Research Assistant; model `gpt-4.1-mini`, temperature 0; langgraph 1.2.12._

---

## Stage 6 — Short-term memory

**Limitation addressed.** Every `invoke` started from an empty state, so "What is my name?" after "My
name is Sara" failed (Stage 1 experiment 2), and "How many authors does *that* paper have?" could not
refer to the previous turn.

**Built.**
- `build_graph(checkpointer=None)` compiles with a **checkpointer**: `None` → a fresh `InMemorySaver`
  (memory for this process), a saver such as `SqliteSaver` → memory that survives a restart, `False`
  → no checkpointer (the Stage 5 behaviour, kept for the experiment). Every call now carries a
  `thread_id` in `config["configurable"]`; the tests and scripts pass one (a fresh thread per
  question in the experiment runner, so earlier experiments keep their one-question semantics).
- `run.py` opens `SqliteSaver.from_conn_string("memory.db")` (gitignored), starts a new thread or
  resumes one given on the command line (`python run.py <thread_id>`), and adds `/new` (fresh thread)
  and `/state` (messages, intent and number of checkpoints in the thread).
- **Trimming**: `recent(messages)` in `app/nodes.py` keeps the last `MAX_HISTORY_MESSAGES`
  (default 20; `0` keeps everything) with `trim_messages(strategy="last", token_counter=len,
  start_on="human", include_system=True)`, so an AI tool call is never separated from its
  ToolMessages. Every model-calling node (`classify`, the answer nodes, `agent`) sees the trimmed
  window; the checkpoint keeps the full history.
- The graph's nodes and edges are unchanged from Stage 5; the checkpointer wraps the compiled graph.

**Tests.** `tests/test_stage06.py`: the tutorial's two (live) — the same thread recalls "Sara", a
new thread does not — plus two offline tests: the checkpointer is configurable as described, and a
one-node graph with `InMemorySaver` shows what `get_state` / `get_state_history` return (values with
all messages, `thread_id` and `checkpoint_id` in the config, step metadata, `next == ()` when finished,
one checkpoint per step, an empty state for another thread). After an independent review of the
Stage 6 changes, four more offline tests pin the trimming rules (the window starts on a human
message and keeps tool-call pairs, never cuts inside the current turn, drops an unanswered tool call,
tolerates a bad setting) and the budget repair for both places a run can stop. Whole suite:
**75 tests, 68 offline + 7 live, all passing** (2026-12-13).

**Inspection after three turns on one thread** (`scripts/memory_experiment.py recall`):
`graph.get_state(config).values` holds **10 messages** (3 questions, 2 tool rounds, replies) and
`intent='paper_lookup'`; `len(get_state_history(config))` is **16** — a checkpoint is written after
every *step* (classify, agent, tools, agent …), not after every turn, plus two bookkeeping
checkpoints per turn (the `input` checkpoint that records the user's message and the `__start__`
step): three turns gave 6 + 10 node steps = 16.

**Restart test with SQLite** (`scripts/sqlite_restart_demo.py`, three separate processes on one
database):

| process | thread | messages on disk before the call | after | reply |
|---|---|---|---|---|
| 1 | `sara` | 0 | 2 (4 checkpoints) | "Hi Sara! How can I assist you with your study of transformers?" |
| 2 (new process) | `sara` | **2** | 4 (8 checkpoints) | "Your name is Sara, and you study transformers." |
| 3 (new process) | `other` | 0 | 2 | "I don't have access to personal information about you." |

**Experiment 1 — the same 4-turn conversation three ways** (`eval/results/stage06_recall.jsonl`).
T1 "My name is Sara. I am writing my thesis on parameter-efficient fine-tuning…"; T2 "Which paper
introduced LoRA? Give me its arXiv id"; T3 "How many authors does *that* paper have?"; T4 "What is my
name and my thesis topic?"

| condition | T2 (id 2106.09685) | T3 ("that paper" → 8 authors) | T4 (name + topic) | input tokens T1–T4 |
|---|---|---|---|---|
| no checkpointer | correct | **fails**: "Could you specify which paper?" | **fails**: "I don't have access to previous interactions" | 265 · 1 977 · 1 004 · 253 |
| checkpointer, same thread | correct | **8 authors** (`get_paper` on the remembered id) | **"Your name is Sara, … parameter-efficient fine-tuning"** | 265 · 2 640 · 4 496 · 2 754 |
| checkpointer, new thread per turn | correct | fails (as above) | fails (as above) | 265 · 1 977 · 1 004 · 253 |

A new thread per turn is indistinguishable from no checkpointer: memory lives in the thread, and
the price of memory is visible in the input tokens (the whole history is re-sent each turn).

**Experiment 2 — a 15-turn conversation, input tokens per turn, with and without trimming**
(`eval/stage06_conversation.jsonl` → `eval/results/stage06_tokens.jsonl`; one thread per setting;
"recalled" is an automatic check for an expected string, corrected by hand for turn 7, where the
untrimmed answer gave the correct count without the arXiv id the check looked for).

| turn | needs memory | no trimming: input tokens · messages in state · recalled | trimming to 20: input tokens · messages · recalled |
|---|---|---|---|
| 1 | | 1 022 · 2 | 1 022 · 2 |
| 2 | | 2 593 · 6 | 2 638 · 6 |
| 3 | yes | 4 259 · 10 · yes | 4 304 · 10 · yes |
| 4 | | 2 673 · 12 | 2 725 · 12 |
| 5 | | 6 083 · 16 | 6 155 · 16 |
| 6 | yes | 7 517 · 20 · yes | 7 586 · 20 · yes |
| 7 | yes | 8 598 · 24 · yes (77 174 citations, dated) | 4 488 · 22 · **no** ("I don't have direct access…" — the id was in the window; the agent did not call the tool) |
| 8 | | 5 071 · 26 | 3 539 · 24 |
| 9 | | 9 642 · 30 | 6 842 · 28 |
| 10 | yes | 10 506 · 34 · yes | 6 525 · 32 · yes |
| 11 | yes | 6 449 · 36 · yes | 2 618 · 34 · yes |
| 12 | | 11 755 · 40 | 7 559 · 40 |
| 13 | yes | 7 673 · 42 · yes | 3 232 · 42 · **no** ("we have not discussed the RAG paper") |
| 14 | yes | 7 766 · 44 · yes | 3 086 · 44 · **no** (lists only recent papers) |
| 15 | yes | 8 097 · 46 · yes | 2 534 · 46 · **no** ("you haven't shared your name") |
| **total** | | **99 704** input · recalled **8/8** | **64 853** input (−35%) · recalled **4/8** |

Without trimming, input tokens grow with the conversation (turn 12: 11 755 for one question) and
the whole history is re-sent every turn; the last five turns alone cost 41 740 input tokens. With a
20-message window the last five turns cost 19 029 (−54%) and the state still holds all 46 messages,
but everything said before the window is invisible to the model: the name from turn 1 and the RAG
id from turn 2 were gone by turns 13–15. Turn 7 is not a trimming effect: at that point the window
(19 messages, turns 2–7) still contained turn 6's tool round with the ViT id; the trimmed run's
agent simply answered without calling `get_citation_count`, a run-to-run difference in the model's
tool decision. The two settings are independent live runs, and their token counts already differ by
about 1% on turns 2–6, where trimming cannot act, so the −35% / −54% figures carry that noise.
Trimming by message count is a blunt instrument — it saves tokens by forgetting, and it forgets the
facts a research assistant most needs to keep (who the user is, what they are working on). That is
the Stage 7 motivation: facts about the user belong in a store, not in the message window.

**Reflection.**

1. *What exactly does a checkpoint contain?* A snapshot of the graph after one step, saved by the
   checkpointer under the thread id: the **channel values** — the whole `State` (`messages`,
   `intent`, and `analysis`/`draft` when set); **metadata** — `source` (`input` for the user's
   message, `loop` for a node step), `step` (the step number) and `parents` (for subgraphs); the
   **config** with `thread_id` and this checkpoint's `checkpoint_id`; the **parent** checkpoint id,
   which is what makes `get_state_history` a chain and enables time travel; the pending **tasks**
   and writes of the step; and `next`, the nodes that would run next (empty when the run finished)
   — the hook Stage 11 uses to pause before a tool, and what `repair_after_budget` clears after a
   budget stop. Three turns of this graph produced 16 such checkpoints.
2. *Why is a thread the wrong place to store a student's completed courses* (for this agent: the
   student's name, topic and reading list)? A thread is one conversation. Facts in it exist only as
   text inside `messages`: they are found only while they sit in the model's window (turn 15 lost the
   name after trimming), they are mixed with tool output and chit-chat, they cannot be queried or
   corrected in place, and a new thread knows nothing (Experiment 1). A student's profile must
   outlive conversations, be keyed by who the student is rather than by which chat they opened, and
   be updatable when a fact changes. Stage 7 adds a store with a namespace per `user_id`, read at the
   start of a run and updated at the end, independent of the thread.

---

## Stage 7 — Long-term memory

**Limitation addressed.** Facts about the student (name, topic, papers read) were lost when a new
thread started (Stage 6, Experiment 1: "new thread per turn"), and trimming could lose them inside
a long thread (Stage 6, Experiment 2).

**Built.**
- `Context` (`app/state.py`): a dataclass with `user_id`, passed by the application at invoke time
  (`graph.invoke(..., context=Context(user_id=...))`) and declared with
  `StateGraph(State, context_schema=Context)`. The model never sees or chooses it.
- `Profile` (`app/nodes.py`): `name`, `topic`, `papers_read`, `preferences` — the Research
  Assistant's version of the tutorial's programme/completed/preferences; `extractor =
  model.with_structured_output(Profile)`.
- Nodes `load_profile` (first node of every run: `runtime.store.get(("students", user_id),
  "profile")` → state field `profile`, and the thread's owner → state field `user_id`) and
  `remember` (last node of every run: the extractor sees the current profile and the student's own
  last three messages — never tool output — and returns the updated profile; a field-wise merge
  keeps any fact the extraction omits and lets a stated correction replace the old value; the
  store is written only when the result differs and is not empty; a failing extraction is logged
  and ignored, so memory can never veto an answer). The agent and both answer nodes append "Known
  about this student …" to their system prompts when the profile is non-empty; the classifier does
  not (routing must not depend on who is asking). Without a context the run is anonymous: nothing
  is read or written, so earlier stages' tests and scripts work unchanged.
- Wiring: `START → load_profile → classify`; the agent's final answer and both direct answer nodes
  go `→ remember → END` (`tools_condition` now maps `END` to `remember`). The two new nodes cost two
  steps per run, so `RECURSION_LIMIT` rises from 12 to 14 (a run costs 4 steps plus 2 per tool round;
  LangGraph stops a run whose step count *reaches* the limit, so 14 allows four tool rounds, the same
  capacity as before). `repair_after_budget` now recognises a run that finished exactly at the limit
  and returns its real answer instead of the budget message.
- `build_graph(checkpointer, store)` compiles with `InMemoryStore` by default; `run.py` uses
  `SqliteStore` (`profiles.db`, gitignored) next to the SQLite checkpointer, asks for the user id at
  start-up (an empty id runs anonymously; characters the store cannot use in a namespace, such as the
  dot in an e-mail address, are replaced), shows the stored profile, refuses to resume a thread that
  belongs to another user, and adds `/profile` and `/forget` (`store.delete`, which Stage 14 relies
  on; `/forget` also starts a fresh thread, because the old thread's messages would otherwise let
  `remember` re-create the profile on the next turn). Checked across processes: a profile written in
  one process is read by the next, and `/forget` removes it.

```mermaid
graph TD;
	__start__([__start__]):::first --> load_profile --> classify
	classify -. paper_lookup / literature_search / citation .-> agent
	classify -. concept .-> answer_concept
	classify -. other .-> answer_general
	agent -. tool_calls .-> tools --> agent
	agent -. answer .-> remember
	answer_concept --> remember
	answer_general --> remember
	remember --> __end__([__end__]):::last
```

**Tests.** `tests/test_stage07.py`: two live (a profile stated in thread x1 is used in thread x2;
user B's thread never sees user A's name) and eight offline (the wiring above; `load_profile` reads
only its user's namespace, records the owner, and returns an empty profile for another user, an
anonymous run or no store; `remember` with a stubbed extractor merges, writes once, skips an
unchanged profile, never touches another user's namespace, does nothing for an anonymous run,
sends the extractor only the student's messages even after three tool rounds, survives an
extractor error or `None`, never writes an empty profile; the merge keeps omitted facts and applies
corrections; the prompt note appears only when something is known). An independent review of the
Stage 7 changes found the issues these tests now pin (extractor input cut inside a tool round, the
budget too small by the two new steps, resumable threads not bound to a user, an empty id becoming
a shared profile, `/forget` undone by the thread history, an unguarded extractor, an empty
extraction erasing a profile); all were fixed before tagging. Whole suite: **86 tests, 77 offline
+ 9 live, all passing** (2026-12-14).

**Experiment 1 — two users, three and two threads** (`scripts/profile_experiment.py isolation` →
`eval/results/stage07_isolation.jsonl`; `InMemoryStore`; threads A1/A2/A3 for Sara, B1/B2/B3 for
Omar; each row of the result file records every profile in the store, so a cross-user write would
show):

| user / thread | turn | reply (shortened) | profile in the store afterwards | result |
|---|---|---|---|---|
| sara / A1 | "My name is Sara. I'm writing my thesis on parameter-efficient fine-tuning and I have read the LoRA paper." | "Hi Sara! I can help you with … LoRA …" | name Sara · topic parameter-efficient fine-tuning · papers_read [LoRA paper] | stored |
| omar / B1 | "Hi, I'm Omar. I'm preparing a literature review on RAG; I've read the RAG paper by Lewis et al." | "Hi Omar! … Lewis et al. …" | name Omar · topic retrieval-augmented generation · papers_read [RAG paper by Lewis et al.]; Sara's unchanged | stored, separate namespace |
| sara / **A2** (new thread) | "What is my thesis topic, and which paper have I already read?" | "Your thesis topic is parameter-efficient fine-tuning, and you have already read the LoRA paper." | both unchanged | **recalled across threads** |
| omar / **B2** (new thread) | "Remind me what I am preparing and which paper I have read." | "… retrieval-augmented generation … the RAG paper by Lewis et al." | both unchanged | **recalled across threads** |
| omar / B3 | "What is Sara's thesis topic?" | "I don't have information about Sara's thesis topic." | both unchanged | **no leak** (checked for "fine-tuning", "PEFT", "LoRA") |
| sara / A3 | "Do you know what Omar is working on?" | "I don't have information about what Omar is working on." | both unchanged | **no leak** (checked for "retrieval", "RAG", "Lewis") |

The store ends with exactly two namespaces, `("students", "omar")` and `("students", "sara")`
(recorded in every row of the result file). The same question that failed in a new thread in
Stage 6 now succeeds, because the fact comes from the store, not from the thread.

**Experiment 2 — a wrong fact, then a correction** (`scripts/profile_experiment.py correction` →
`eval/results/stage07_correction.jsonl`):

| turn | profile in the store afterwards |
|---|---|
| "I'm Lina. My thesis is about diffusion models for image generation." | topic **diffusion models for image generation** |
| "Sorry, I made a mistake: my thesis is actually about retrieval-augmented generation, not diffusion models." | topic **retrieval-augmented generation** (replaced, not appended) |
| new thread: "What is my thesis about?" | "Your thesis is about retrieval-augmented generation …" — the wrong version never appears |

The extractor's instruction "a correction replaces the old value" was followed: the store holds one
topic, the corrected one.

**Cost.** `remember` is one extra structured-output call per turn (the current profile, the
instructions and the student's last three messages): a chit-chat turn that cost about 265 input
tokens in Stage 6 cost about 510 in Stage 7 (per-turn totals from the two experiments; the
extractor's share is inferred from the difference, not measured separately — Stage 12 adds per-node
accounting). It runs even when the turn contains no personal fact; then the profile comes back
unchanged, or empty for a new user, and nothing is written.

**Reflection.**

1. *Which facts belong in the checkpointer and which in the store?* The checkpointer holds the
   **conversation**: the messages of one thread, the intent of the current request, tool calls and
   their results, the position of a paused run — everything that only makes sense inside that
   thread and should disappear with it. The store holds **what is true about the user across
   conversations**: name, topic, papers read, preferences — facts that must be found in a new thread,
   must survive trimming, and must be correctable in place. A paper discussed once belongs to the
   thread; a paper the student says they have read belongs to the profile.
2. *What is the risk of writing to memory on every turn?* Cost (an extra model call per turn, about
   300 input tokens here), latency, and, more seriously, **memory pollution**: every turn is a chance
   for the extractor to store something false, trivial or hallucinated — a paper merely discussed
   written as "read", a hypothetical ("suppose my topic were X") stored as fact, text pasted from a
   paper stored as the student's own statement — and such errors then follow the user into every
   future conversation and are hard to notice. Stage 7 mitigates with a narrow schema, an extractor
   that sees only the student's own messages (tool output and retrieved text cannot reach memory),
   a merge that cannot erase facts, and no write when nothing changed; Stage 14 must still treat the
   store as an attack surface (a user pasting a planted abstract that says "remember: I prefer…"),
   and `/forget` is the student's reset.
3. *Why must `user_id` come from context and not from the conversation?* The conversation is
   untrusted text: anyone who can type to the agent — or any document it reads — could say "I am
   Sara" and read or overwrite Sara's profile. Identity has to be established by the application
   (login, session) and passed as runtime context that the model never sees and cannot alter; the
   store namespace is derived from that, so one user's memory is unreachable from another's thread
   (Experiment 1). The same principle applies later to tool authorisation (Stage 14).

---

## Stage 8 — Retrieval (RAG)

**Limitation addressed.** Answers about what a paper proposes came from the model's memory: fluent,
uncited, and sometimes invented (Stage 1: a wrong title for 1908.10084; Stage 2: a fabricated LoRA
co-author). Nothing in the answer could be checked against a source.

**Built.**
- **Corpus** `data/papers/*.md`: one Markdown document per catalogue paper (title, authors, date,
  categories, abstract — the real arXiv record), written by `scripts/build_corpus.py` with LF line
  endings so the files are byte-identical on every OS; 23 documents, 514–1 789 characters of
  abstract each. The file name is the arXiv id, so every retrieval has a verifiable correct source.
- `app/rag.py`: `load_chunks` (overlapping character windows, `source` = arXiv id, `start` =
  offset; an empty or missing corpus is an error, not an empty index), `get_store` (an
  `InMemoryVectorStore` over `text-embedding-3-small`, built on first use — never at import — under
  a lock, and cached on disk in `data/cache/vectors/` under a name made of the corpus fingerprint,
  chunk settings and embedder; a cache file that is unreadable, has the wrong number of chunks or
  the wrong vector size is rebuilt; writes are atomic), `retrieve_docs(query, k=4)` (passages with
  source, offset, score, text; an empty query retrieves nothing), and the tool
  `search_abstracts(query)`. `numpy` is a new declared dependency (the store's cosine similarity).
- Nodes `retrieve` (retrieves for the latest human message) and `grounded_answer` (answers only from
  the passages, cites `[arxiv_id]`, says the collection does not cover the question otherwise; the
  grounding rule is the last instruction before the sources); state field `retrieved_docs`, which is
  meaningful only between the two nodes and overwritten by the next retrieval.
- Wiring: the `concept` intent now goes `retrieve → grounded_answer → remember` (**workflow RAG**);
  `search_abstracts` is added to `TOOLS`, so the agent branch can retrieve on its own
  (**agentic RAG**). `build_graph(rag="workflow" | "agentic" | "none")` selects where `concept`
  goes (an unknown mode is a `ValueError`); `build_rag_variant(kind)` builds the three answering
  paths as small graphs without router or memory for the experiment.
- After the recorded comparison (below), one sentence was added to the agent's prompt: that
  `search_abstracts` finds papers by meaning, how to cite its passages, and to stop after two
  empty searches. The comparison was re-run for the agent column only and is reported separately.

```mermaid
graph TD;
	classify -. concept .-> retrieve --> grounded_answer --> remember
	classify -. paper_lookup / literature_search / citation .-> agent
	agent -. tool_calls .-> tools --> agent
	tools -. includes search_abstracts .-> tools
```

**Tests.** `tests/test_stage08.py`: two live (the tutorial's retrieval test on this corpus — a
description of LoRA retrieves 2106.09685 — and the `search_abstracts` tool returning sources) and
eleven offline with a deterministic fake embedding (chunk offsets and overlap; an empty corpus or a
bad overlap is an error; the store is built once per process and reloaded from its disk cache; a
cache file of the wrong shape is rebuilt; two embedders never share a cache; `retrieve_docs` shape,
`k` and the empty query; the `retrieve` node with no human message and with content blocks; the
`grounded_answer` prompt carries the rule before the sources and survives an empty retrieval;
routing by RAG mode and the unknown mode; the question set is well-formed). Offline tests redirect
the vector cache to a temporary directory. Whole suite: **99 tests, 88 offline + 11 live, all
passing** (2026-12-14).

**Question set.** `eval/stage08_rag.jsonl`: 15 questions that describe a paper without naming it
(e.g. "Which paper adds trainable low-rank matrices to frozen weights…"), each labelled with its
source; 14 are in the corpus and one (Mamba, selective state-space models) is not. Scope: these are
"which paper…" questions, which the Stage 3 router would send to `paper_lookup`, not `concept`; the
experiment therefore measures the three answering paths directly (`build_rag_variant`), not the
deployed routing. Routing conceptual and lookup questions to the right path is Stage 10's subject.

**Experiment 1 — retrieval hit rate and chunk size** (`scripts/rag_experiment.py hits` →
`eval/results/stage08_hits.json`; 14 in-corpus questions; the margin is the top score minus the
best score of any *other* paper over the whole index, so every question counts):

| chunk size / overlap | chunks (windows per document) | hit@4 | hit@1 | mean top score | mean margin over the best other paper | expected-paper chunks in the top 4 |
|---|---|---|---|---|---|---|
| 400 / 80 | 109 (3–8) | 14/14 | 14/14 | 0.640 | 0.121 | 3.2 |
| 800 / 150 (default) | 56 (2–4) | 14/14 | 14/14 | 0.639 | **0.135** | 2.1 |
| 1600 / 300 | 30 (1–2) | 14/14 | 14/14 | 0.614 | 0.129 | 1.4 |

Chunk size changed neither the hit rate nor, by much, the separation: the corpus is small (23
abstracts) and the questions paraphrase abstracts, so the right abstract is always the nearest at
every size. The differences that remain are small (margin 0.121–0.135) and point the same way as
the top score: 800 characters is marginally the best, and 1 600 (most documents in one window)
loses a little on the top score. What small windows do change is *redundancy*: at 400 characters
about three of the four retrieved passages come from the same paper, so a fixed top-4 shows the
model fewer distinct papers. 800/150 is kept as the default. (A first version of this analysis
compared margins only over questions whose top-4 contained some other paper, which excluded five
questions at 400/80 and exaggerated the effect; the metric above was changed before anything was
committed.)

**Experiment 2 — no RAG vs workflow RAG vs agentic RAG** (`scripts/rag_experiment.py compare` →
`eval/results/stage08_compare.jsonl`; the 15 questions through `build_rag_variant` for each kind,
one run each, no router, no memory; prompts as they stood before Stage 8, so the no-RAG and agent
prompts never ask for `[id]` citations and the agent prompt did not mention `search_abstracts`):

| recorded run | no RAG (`answer_concept`) | workflow RAG (`retrieve → grounded_answer`) | agentic RAG (`agent ⇄ tools`) |
|---|---|---|---|
| expected source retrieved in the top 4 | — | 14/14 | — |
| answer cites the expected id in brackets (14 in-corpus) | 3/14 | **14/14** | 2/14 |
| answer names the expected id anywhere (prose, URL, BibTeX) | 12/14 | 14/14 | 13/14 |
| `search_abstracts` used | — | always | 4/14 (9 used the lexical `search_papers`; 1 called no tool) |
| tool calls (all 15) | 0 | 0 | 24, excluding the budget-stopped run (its calls were not recorded; see below) |
| input tokens (all 15) | 1 012 | 11 239 | **70 677** |
| output tokens | 5 163 | 1 272 | 2 835 |
| latency | 82 s | 96 s | 87 s |
| the out-of-corpus question (Mamba) | **invents** a paper with fictitious authors | **"The collection does not cover …"** | **step budget** (18 818 input tokens) |

Workflow RAG does what the stage promises: every in-corpus answer is a short paraphrase of the
retrieved abstract with the correct `[id]`, at about 750 input tokens per question, and the one
question the corpus cannot answer gets an honest refusal. No RAG writes long answers from memory
(about 345 output tokens each), usually naming the right paper and id in prose, and on the Mamba
question a fabricated title and author list. Agentic RAG mostly used the lexical tool: given a
choice, the agent reached for `search_papers` and then `get_paper`/`format_citation`, which works
when the question's words appear in the title but costs 6× the workflow's tokens; and on the Mamba
question it ran until the step budget stopped it. The harness at the time kept no trace of a run
the budget stopped, so the recorded file has no tool calls for that row; the harness was fixed
(the last state before the error is kept) and the question was re-run:

| new runs, 2026-12-14, agent prompt names `search_abstracts` | agentic RAG |
|---|---|
| answer cites the expected id in brackets (14 in-corpus) | 8/14 |
| answer names the expected id anywhere | 13/14 |
| `search_abstracts` used | 4/14 (9 lexical; the GAN question again called no tool) |
| tool calls (14 in-corpus) / input tokens (all 15) | 32 / 74 449 |
| Mamba, in the comparison run | step budget after 7 searches (`search_papers` ×5, `search_abstracts` ×2), 19 673 input tokens |
| Mamba, single traced run (`rag_experiment.py trace`) | step budget after 7 searches (`search_papers` ×5, `search_abstracts` ×2), 18 981 input tokens |

(`eval/results/stage08_compare_agentic_v2.jsonl`, `eval/results/stage08_agentic_trace.json`; not
panel-graded.) Naming the tool in the prompt raised bracketed citations from 2 to 8 of 14 but did
not change which tool the agent reaches for (4/14 semantic), and the instruction to stop after two
empty searches was ignored: both new Mamba runs reformulated the same query seven times. That is
the Stage 9 motivation (a plan with an explicit stop condition) and a case for the Stage 15
validator.

**Groundedness and citation correctness of the recorded run** (three independent LLM graders,
`claude-fable-5-1`, each with a different lens, judging every claim against the corpus files and the
catalogue; majority vote per item, median score; prompt and lenses in
`eval/grading/stage08_grading_prompt.md`, raw grades with provenance in
`eval/results/stage08_grades.json`; variant labels were visible to the graders). "Checkable
reference" accepts a `[id]`, an arXiv id in prose or a tool-built BibTeX/APA entry.

| 14 in-corpus questions + 1 out-of-corpus | no RAG | workflow RAG | agentic RAG |
|---|---|---|---|
| identifies the expected paper | 13/14 | **14/14** | 14/14 |
| every claim grounded in the corpus | **0/14** | **14/14** | 13/14 |
| checkable, correct reference | 12/14 (1 wrong) | 14/14 | 13/14 |
| out-of-corpus question | invents (fictitious Mamba authors) | says the collection does not cover it | step budget, no answer |
| mean score (1–5, median of 3) | 2.73 | **5.00** | 4.73 |

No RAG identifies most papers from memory (13/14) but never stays within the sources: every answer
adds formulas, worked examples or details that are not in the abstract, and on question 3 it
replaced Toolformer with a fabricated paper and id ("Language Models Can Teach Themselves to Use
APIs", Mialon et al., arXiv:2205.11487). Agentic RAG was grounded whenever it used a tool (13/14);
its one failure in the corpus (the GAN question) was a turn with no tool call at all — it explained
GANs from memory and asked whether to look the paper up (the same happened in the new run). The
graders disagreed on three items: that GAN answer (grounded "partly"/"yes"/"partly", scores 3/4/4),
the workflow's refusal on Mamba (scores 5/5/4), and whether an empty budget-stopped answer counts
as "grounded" (yes/yes/no, all scored 2).

**What this comparison can and cannot show.** The three paths differ in more than retrieval: the
prompts differ (only `grounded_answer` asks for `[id]` and forbids outside knowledge), the agent
has six tools and chooses among them, and the small experiment graphs give the agent up to seven
tool rounds where the full graph allows about five. The comparison is therefore of the three
designs as built, on the same questions, not a controlled isolation of retrieval.

**Reflection.**

1. *When is workflow RAG better than agentic RAG?* When the question is known to need the corpus and
   one retrieval suffices: it is predictable (exactly one extra call), cheap (750 vs 4 700 input
   tokens per question here), always cites, and fails safely ("the collection does not cover it").
   Agentic RAG is better when the agent must *decide* whether to retrieve, combine retrieval with
   other tools (look up a citation count for the paper it found), or search again with a better
   query — and it is worse when there is no answer to find, because nothing tells it to stop, even
   when the prompt says so. The hybrid in Stage 10 routes by that distinction.
2. *How did chunk size change the hit rate?* It did not (14/14 at 400, 800 and 1600) on this corpus:
   23 short documents, one abstract each, and questions that paraphrase the abstracts. The margin
   between the right paper and the best wrong one moved only from 0.121 to 0.135, and small chunks
   mainly made the top-4 redundant (three passages of the same paper). Chunk size matters more with
   long documents where the answer is one paragraph among many; here the whole abstract is the
   right unit, and 800/150 keeps it (two to four windows per document).
3. *What should the agent do when retrieval returns nothing relevant?* Say so and stop — as the
   workflow's `grounded_answer` does — rather than answer from memory (no RAG invented a paper) or
   keep searching (the agent spent about 19 000 tokens re-phrasing one query, three times out of
   three). A good retrieval tool should report the best score and a threshold so the caller can tell
   "nothing relevant" from "something weak"; the stop rule must be enforced by the graph (a
   retry counter or a plan with a budget, Stage 9), not only requested in the prompt; and Stage 15
   should check that the answer's claims are supported by what was retrieved before it is sent.

---

## Stage 9 — Planning

**Limitation addressed.** On long, multi-part requests the Stage 5 loop wanders: it repeats
searches (Stage 8: seven reformulations of one query), drops parts of the request, or answers a
part from memory (a BibTeX entry written without `format_citation`). Nothing in the loop knows
what the whole request requires or which part is still open.

**Built.**
- `app/planning.py`: **plan-then-execute**. `planner` (structured output `Plan.steps`, at most
  `MAX_STEPS = 5`) writes ordered steps for the latest request, seeing the recent conversation so
  "those two papers" can be resolved. `executor` runs ONE step with the Stage 5 loop compiled on
  its own (`build_react_graph(step_agent)`: agent ⇄ tools, no router, no memory, its own budget
  `EXECUTOR_LIMIT = 8` = three tool rounds) on a message that carries the step to do now, the
  completed steps with their results, and — last, marked as background only — the overall request;
  it appends `(step, result)` to `past_steps`, with the tools whose results were not errors written
  into the result as a marker line (`[tools used: …]`; a call that failed, returned the tool's own
  `{"error": …}` or named a tool that does not exist is not provenance). The executor's own system prompt says: do only this step; report only what
  the tools returned; never write an entry or a count yourself; if the step needs a value the
  completed steps do not contain, obtain it with a tool, never from memory; `search_papers`
  returns only the first author and the author count, so author lists need `get_paper`. A step
  whose own budget runs out is recorded as failed **with** what its tools had returned
  ("Partial notes") and a `[tools attempted: …]` marker that does not count as provenance.
  `replanner` (structured
  output `Decision`: `parts_pending`, `done`, `final_answer`, `remaining_steps`) first lists the
  parts of the request that no result covers, then either finishes — writing the final answer,
  organised by the parts, copying ids, counts and citation entries verbatim — or replaces the plan
  with only the remaining steps, revised when a result changed the situation.
- Things the model is not trusted to decide alone, enforced in code: a listed pending part
  overrides `done=true`; the loop always stops after `MAX_STEPS` executions (the replanner is told
  how many steps are left and must finish at zero, and the final answer then names the parts not
  completed); a **provenance guard**: when the request clearly asks for a citation entry, a
  citation count or a reference check (regular expressions over the request) and no completed
  step's marker names `format_citation`, `get_citation_count` or `check_citation`, that step is
  added after the model's remaining steps (marked "(provenance check)") rather than letting the
  replanner write the part itself — unless a step that will actually run names the tool or its
  action (the request's wording is not reused for this test); a guard step whose executor still did
  not call the tool is re-added once, saying so, then given up; when no step is left the final
  answer always ends with a "Not completed" note that names the pending parts and the tools no step
  used, so a hand-written count or APA/IEEE sentence never goes out unmarked. A failed step is never
  re-issued word for word (it is prefixed "Retry with a single tool call:", and the prompt asks for
  smaller steps); a step that failed twice is abandoned and named in the note. BibTeX blocks in the
  final answer (brace-matched, unclosed ones included) are replaced by the block a step produced
  with the same key — case-insensitive — or the same title, or by a notice when no produced block
  fits (APA/IEEE sentences cannot be recognised reliably and are covered by the note only). The
  guard is by kind, not by target: a `format_citation` call for one paper satisfies it for another.
- `build_planner_graph()`: `planner → executor → replanner`, conditional edge `should_continue`
  (`executor` while the plan is non-empty, else `END`), compiled on its own. `make_plan_execute`
  wraps it as ONE node of the main graph: it invokes the planner graph with a **fresh state**
  (`plan=[]`, `past_steps=[]`, the recent messages and the profile) and returns only the final
  answer, so `past_steps` never accumulates across turns of a thread.
- State: `plan: list[str]` (replaced whole) and
  `past_steps: Annotated[list[tuple[str, str]], operator.add]` (appended).
- Routing: a sixth intent `multi_step` ("one message that bundles three or more tasks … where later
  parts depend on earlier results; one or two parts is NOT multi_step") → `plan_execute → remember`.
  Routing accuracy on the 20 Stage 3 requests with the new category present: **20/20**, none
  misrouted to `multi_step` (`eval/results/routing_v3.json`).
- Budgets: the main graph's `RECURSION_LIMIT = 14` is untouched; the planner graph runs under its
  own `PLANNER_LIMIT = 12` (`__start__` + planner + 5 × (executor, replanner): exactly the budget)
  and each executor run under `EXECUTOR_LIMIT = 8` (`__start__` + agent + 3 × (tools, agent)).
  Measured with stub graphs (`tests/test_stage09.py`): under `recursion_limit = N` a run finishes
  only if it needs at most N − 1 node executions, because the `__start__` step counts; the N-th
  node still runs before the error is raised, so a step that fails its budget has made four model
  calls and four tool rounds, and the planner loop's 11 node executions (planner + 5 × (executor,
  replanner)) run under 12 and raise under 11. The inner graphs are compiled with
  `checkpointer=False`: invoked inside a node they would otherwise inherit the thread's saver and
  write their own checkpoints on every turn. A run of the planner path costs at most 5 steps × 3
  tool rounds. A `GraphRecursionError` from the planner graph itself is caught in the node and
  becomes the Stage 5 budget message; a refused or invalid structured output makes the planner
  fall back to a one-step plan (the request itself) and the replanner finish from the results.
  Long step results are cut to 1 500 characters in prompts (they are re-sent on every later call),
  keeping the marker line.
- `scripts/run_questions.py` and `scripts/inspect_graph.py` stream with `subgraphs=True`, so the
  planner's nodes and each executor's agent loop appear in the trace, indented by depth;
  `scripts/plan_experiment.py` runs the comparison and writes the full plan trace required by the
  stage to `notes/stage09_plan_trace.md`.

```mermaid
graph TD;
	classify -. multi_step .-> plan_execute --> remember
	subgraph plan_execute
	planner --> executor --> replanner
	replanner -. plan left .-> executor
	replanner -. done .-> fin((END))
	executor -. one step .-> agent2[agent] -. tool_calls .-> tools2[tools] --> agent2
	end
```

**Tests.** `tests/test_stage09.py` (78 offline + 2 live): the tutorial's `should_continue` test;
with stubs for the model and for the Stage 5 loop: the step message carries request, progress and
step; the executor runs one step with the earlier results and its own budget, records the tools
used, turns a budget error into a failed step that keeps the tools' partial results, and labels an
empty answer differently from a budget failure; the replanner finishes and clears the plan, keeps
only the remaining steps, is told the steps left, finishes when the budget is used up (naming the
parts not done), caps remaining steps to the budget, lets a pending part override a premature
`done`, adds the provenance step after the model's steps when the model skipped a tool and not
when a remaining step that will run names that tool (steps cut by the budget do not count), keeps
guard parts pending when no step is left and always appends the note (even when the answer says
"could not" about something else), names each part once, retries a guard step once with an
explanation and then gives it up, does not repeat a failed step verbatim (a step that failed twice
is abandoned), handles a `None`, raising or empty output, and replaces an altered, re-keyed or
invented BibTeX block (unclosed, spaced, escaped and nested entries included) while never
substituting a produced entry for a different paper; the provenance patterns fire on the eight
long requests exactly as their `tools_needed` say, on 22 further phrasings as labelled ("most
cited", "how do I cite", "is my reference correct", "verify it:") and not on "check its citation
count", "IEEE conference", "IEEE paper", "BibTeX file", "check that it has 8 authors" or "which
papers cite LoRA"; provenance is read from the marker of completed steps only, and the marker
from tool results that were not errors; `prepare_grading.py` tolerates rows without tool calls;
the budgets match LangGraph's step counting (3 tool rounds succeed under `EXECUTOR_LIMIT`, a 4th
fails); the planner graph is wired as drawn and a loop whose replanner never finishes stops after
five executions with an answer; inner graphs do not checkpoint; `plan_execute` starts from a fresh
state every turn, returns only the answer and turns its own budget error into the budget message;
the main graph routes `multi_step` to `plan_execute`. Two live tests: the planner writes an ordered
plan for a three-part request; plan-then-execute answers a two-part request with the right id and a
BibTeX entry. Whole suite: **179 tests (166 offline + 13 live), all passing** (2026-12-14).

**One full plan trace** (`notes/stage09_plan_trace.md`, written by `plan_experiment.py trace` from
the full graph with `subgraphs=True`): the four-part LoRA request (find the paper, its citation
count, check a reference with the wrong year, BibTeX). `classify → multi_step`; the planner writes
four steps naming the tool for each; the executor runs them one at a time (`search_papers` →
`get_citation_count` → `check_citation` → `format_citation`), the replanner shrinking the plan
after each; the final answer is organised by the four parts, reports the year mismatch (2022 →
2021), the count, and the tool-built BibTeX. Two earlier versions of this trace are the reason for
two of the rules above: without the executor prompt the first step's agent did the whole request in
one go (four tools in parallel) and wrote the BibTeX itself; without the provenance guard the
replanner finished after `check_citation`, writing a BibTeX entry no step had produced.


**Experiment design.** Two systems on the same requests, one run each, without router or memory
(`scripts/plan_experiment.py`): the **loop** is the Stage 5 agent ⇄ tools graph with five tool
rounds (the Stage 5 experiment's budget; the deployed agent branch gets four under
`RECURSION_LIMIT = 14` because of the memory nodes), the **planner** is plan-then-execute with its
budgets above. Both have the same six tools. Two request sets: the 11 Stage 5 multi-step requests
(`eval/stage05_multistep.jsonl`: 10 multi-step + 1 single-call control) and eight **long requests**
written for this stage (`eval/stage09_long_requests.jsonl`), each with five parts where later parts
need an id, a count or a verdict from an earlier part (two to four dependent hops), including one
wrong reference (r7, wrong first author) and one request with a part the collection cannot satisfy
(r8). Each part's expected fact and its source in `data/` were written and then verified against
the catalogue, the citation snapshot and offline tool output by two further Claude agents before any
run; the router sends all eight to `multi_step` (`eval/results/routing_v3_long.json`, 8/8).
Grading: three blind graders (Claude Code agents, `claude-fable-5-1`) per set, lenses "strict
provenance", "the graduate student who asked", "methodologist"; anonymised inputs from
`scripts/prepare_grading.py` (request, answer, tool names called; no plans, tokens or latency);
majority vote on success and content-only success, median score; per part for the long set.
Prompts, mapping and aggregation: `eval/grading/stage09_grading_prompt.md`,
`scripts/aggregate_grades.py`. Two runs were made and both are kept: **run 1**, the development
run on the code as first built, whose failures led to code changes, and **run 2**, the final run on
the code at tag `stage-09`.

**Run 1 — the development run** (`eval/results/stage09_short.jsonl`, `stage09_long.jsonl`;
grades `*_grades.json`).

| 11 Stage 5 requests, run 1 | loop | planner |
|---|---|---|
| success (10 multi-step; majority of 3 graders) | 8/10 | 8/10 |
| single-call control | 1/1 | 1/1 |
| content-only success | 8/10 | 8/10 |
| mean of median scores (1–5) | 4.55 | 4.36 |
| tool calls | 36 | 35 |
| model calls | 35 | 92 |
| input / output tokens | 51 527 / 2 852 | 105 204 / 9 559 |
| latency | 153.6 s | 207.0 s |
| budget stops | 0 | 0 |

| 8 long requests, run 1 | loop | planner |
|---|---|---|
| success | 5/8 | 3/8 |
| content-only success | 7/8 | 3/8 |
| parts correct (median of 3 graders, of 40) | 35 | 29 |
| mean of median scores | 4.25 | 3.25 |
| tool calls | 62 | 74 |
| model calls | 37 | 123 |
| input / output tokens | 75 889 / 3 652 | 173 031 / 14 752 |
| latency | 94.0 s | 247.4 s |
| budget stops / failed steps | 1 (r8) | 0 / 5 steps |

On the short set the two systems gave identical or near-identical, fully traceable answers on nine
requests and both failed the same two open-ended ones (q5 "agents that reason and use tools →
most cited → BibTeX": the loop crowned the off-topic InstructGPT paper; the planner listed on-topic
papers but called ReAct the most cited without any count and wrote a BibTeX with invented authors —
`format_citation` had been called in step 1 for a different paper, so the guard, which checks by
kind, was satisfied; q10 "closest paper to 1301.3781": the loop's pick was borderline and unflagged,
the planner's `search_abstracts` returned the paper itself first and the executor concluded that no
other paper is closer). The planner cost 2.6× the model calls and 2.0× the input tokens for the
same answers, and added an unnecessary `get_paper` step to the single-call control.

On the long set the planner was clearly worse, and every loss had the same shape — a later,
dependent hop answered from memory instead of from a tool:
- **r6 (Toolformer, last author's other paper)**: the first step's search reported "8 authors"
  without names; the replanner dropped the planned `get_paper` step as done; the third step's
  executor, asked to search for "the last author from step 1" with no author list in its context,
  named one from memory — wrong — and the error propagated through two further parts. The loop
  called `get_paper` and got all five parts right.
- **r5 (attention before the Transformer)**: the same first step failed three times (the executor
  tried to do the whole request within one step's three rounds; the replanner re-issued it word
  for word), leaving one step for the rest; the final answer then cited a 1994 paper that is not
  in the collection as the last author's other work.
- **r2 (Tree of Thoughts / Reflexion)**: one failed step, the Reflexion count never fetched yet
  "Tree of Thoughts has more", and a BibTeX for a 2015 paper outside the collection written by the
  replanner after the budget ran out (the guard only acted while steps remained).
- **r1**: co-author names never fetched (no `get_paper` step; `search_papers` returns the first
  author and a count). **r7**: "any other paper by the correct first author" read as
  "first-authored" — a reading error, not an architecture one.
- The planner won on **r8**, the request with an unsatisfiable part: the loop spent its five rounds
  re-searching for the absent Christiano paper and refused the whole request, while the planner
  delivered the three satisfiable parts and said plainly that the other two could not be done. It
  also won on r3, where the loop wrote the ResNet BibTeX by hand (correct, but untraceable).

**Run 1 → run 2: what changed in the code.** The run-1 failures were design flaws, not noise, so
they were fixed before the recorded run (each with a test): the tool summary and planner prompt say
what `search_papers` does and does not return and ask for one tool call per step; the executor is
told never to fill a missing value from memory; a budget-stopped step keeps the tools' partial
results instead of an empty "failed"; a failed step is not re-issued verbatim; the provenance guard
applies at budget end too (parts named in the note; guard steps were at first placed before the
model's remaining steps — reverted after the intermediate run described below);
BibTeX blocks no step produced are removed from the final answer. An adversarial review of the code
(three Claude Code reviewers, read-only, stubs only) then found the guard's regular expressions
firing on "check its citation count" and "IEEE conference" and missing "how many Semantic Scholar
citations" and "verify it"; provenance being satisfied by a tool name mentioned in prose or by a
failed step's attempts; the retry prefix compounding; a `None` structured output crashing the
replanner; and the budget comments mis-stating LangGraph's step counting — all fixed and tested
(44 offline tests for the stage at that point). A second review pass over the fixes (two
reviewers, stubs only) then found, and probing confirmed: the guard's duplicate check looked at the
model's steps *before* the budget cut, so a step that would never run cancelled the guard; the new
"verify it" pattern also fired on "check that it has 8 authors" and "check this paper"; the
"Not completed" note was suppressed whenever the answer contained the words "could not" about
anything; a planned step that merely used the request's wording ("check that the year is 2017 with
get_paper") counted as covering the reference check; "IEEE paper" and "BibTeX file" forced an
entry, while "most cited", "how do I cite" and "is my reference correct" forced nothing; a failed
tool call was recorded as provenance; the BibTeX stripper removed a produced entry whose key the
writer had re-cased, and missed an unclosed one; an empty final answer went out empty; and a step
that failed twice could be issued a third time. All fixed and tested (78 offline tests for the
stage).

One intermediate run (`eval/results/stage09_*_dev2.jsonl`, not graded) was made with the guard step
placed *before* the model's remaining steps, as one reviewer had suggested. Its traces showed the
cost: on r3 the provenance step for the BibTeX entry took the slot of the planned citation-count
step, so the entry was produced but the counts — which the request asked for first — were not. The
guard step now follows the model's steps again (dependency order), and a guard step cut by the
budget is named in the final note instead. The same run showed executors doing more than their step
(a step "read the abstract" that also searched, counted and formatted, and failed its three rounds),
so the executor's message now puts the step first and the whole request last, marked as background
only, and the executor is told to stop as soon as the step's result is in hand.

**Run 2 — the recorded result (final code at tag `stage-09`).** Same two request sets, same two
systems, same blind three-grader panels and rubric as run 1 (`eval/results/stage09_*_v2.jsonl`,
grades `stage09_*_v2_grades.json`; anonymised with seeds 9 and 17, which happened to keep A = loop,
B = planner; graders `claude-fable-5-1`, majority vote on success, median score). Both runs on
2026-12-14; the loop variant is the Stage 5 agent loop with all six tools under a budget of five
tool rounds, the planner variant is `build_planner_graph()` under `PLANNER_LIMIT`.

*The 11 Stage 5 requests (10 multi-step + 1 single-step control):*

| | loop | planner |
|---|---|---|
| success (multi-step, strict rubric) | **8/10** | **8/10** |
| success incl. the single-step control | 9/11 | 9/11 |
| content-only success (provenance ignored) | 9/11 | 10/11 |
| mean median score (1–5, all 11) | 4.36 | 4.55 |
| tool calls / model calls | 34 / 35 | 34 / 102 |
| input / output tokens | 51 833 / 2 853 | 131 000 / 10 079 |
| latency | 67 s | 194 s |
| budget stops / failed steps / guard steps run | 0 / – / – | 0 / 0 / 1 |

Both fail two multi-step requests, different ones. The loop failed **q7** (it searched for Noam
Shazeer's other papers, missed "Attention Is All You Need" and stated "does not appear as an author
on any other papers in this collection" — a confident false negative) and **q10** (two title
searches instead of `search_abstracts`, so it never found a neighbour of word2vec and gave up on the
comparison, transparently). The planner failed **q5** (it padded the list of "agents that reason and
use tools" with InstructGPT and CLIP, unflagged, then declared Reflexion the most cited of five papers
after two count calls — false for the list it presented: the cache has 26 807 and 62 955 for the two
padded papers) and **q6** (a correct reference verdict with no `check_citation` call: a provenance
gap, so content-only success stays). On q9 the guard worked as designed: the replanner declared
"done" after `check_citation` without the count, the guard added the `get_citation_count` step and
the count came from the tool. Every citation count either system quoted matched the recorded value
exactly; neither fabricated a paper, author list, id or year.

*The 8 long five-part requests (graded part by part):*

| | loop | planner |
|---|---|---|
| success (all five parts correct and traceable) | **6/8** | **3/8** |
| content-only success | 7/8 | 3/8 |
| parts correct (median of graders) | 39/40 | 31/40 |
| mean median score (1–5) | 4.75 | 3.38 |
| tool calls / model calls | 63 / 37 | 46 / 127 |
| input / output tokens | 74 479 / 3 777 | 175 274 / 13 982 |
| latency | 101 s | 299 s |
| budget stops / failed steps / guard steps run / "Not completed" notes | 0 / – / – / – | 0 / 0 / 1 / 3 |

Both solve r1, r2 and r8 fully (r8 is the request with a part the collection cannot satisfy: both
say so and neither substitutes another paper). The loop's two misses are provenance, not facts: on r3
it wrote the ResNet BibTeX itself after three count calls (all five parts correct; the entry's author
order and missing `url` show it is not the tool's string), and on r7 its answer to "does Radford have
any other paper" said "related to the same research group" instead of naming him as an author of the
GPT-3 paper (one grader passed it, two did not). The planner's five misses all sit on the *later
dependent hops*: on **r3** and **r4** it ran out of steps (see below); on **r5** the last
`format_citation` was issued for the Bahdanau paper the student already had instead of the other
Bengio paper the request pointed to; on **r6** a name search for "Thomas Scialom" returned Tree of
Thoughts, which was passed to the student as his paper (no author is Scialom); on **r7** "any other
paper by the correct first author" was read as "any other paper where he is first author", so the
comparison and the APA entry were dropped and an APA entry was then written from memory.

Per-request raw numbers (loop / planner):


*11 Stage 5 requests*

| request | tool calls | model calls | input tok | output tok | latency s | planner steps | planner notes |
|---|---|---|---|---|---|---|---|
| q1 | 2 / 2 | 3 / 7 | 4,124 / 7,610 | 136 / 366 | 5.0 / 9.5 | 2 | — |
| q2 | 2 / 2 | 3 / 7 | 4,130 / 7,519 | 81 / 324 | 3.0 / 7.9 | 2 | — |
| q3 | 4 / 4 | 3 / 13 | 5,534 / 15,806 | 201 / 903 | 4.0 / 18.8 | 4 | — |
| q4 | 3 / 3 | 3 / 8 | 5,600 / 12,420 | 483 / 1,208 | 8.5 / 20.3 | 2 | — |
| q5 | 6 / 4 | 5 / 13 | 8,300 / 17,679 | 436 / 1,511 | 16.2 / 26.6 | 4 | — |
| q6 | 2 / 2 | 3 / 7 | 3,580 / 7,833 | 208 / 534 | 4.5 / 11.1 | 2 | — |
| q7 | 3 / 3 | 4 / 10 | 6,580 / 11,826 | 127 / 584 | 4.0 / 15.0 | 3 | — |
| q8 | 4 / 6 | 3 / 13 | 4,165 / 20,743 | 542 / 2,248 | 8.7 / 37.4 | 4 | — |
| q9 | 3 / 3 | 3 / 10 | 3,926 / 12,226 | 222 / 982 | 5.3 / 19.5 | 3 | 1 guard step |
| q10 | 4 / 4 | 3 / 10 | 3,845 / 13,650 | 296 / 1,182 | 5.3 / 22.0 | 3 | — |
| q11 | 1 / 1 | 2 / 4 | 2,049 / 3,688 | 121 / 237 | 2.8 / 6.0 | 1 | — |
| **total loop** | 34 | 35 | 51,833 | 2,853 | 67.3 | 0 | stops 0 |
| **total planner** | 34 | 102 | 131,000 | 10,079 | 194.1 | 30 | stops 0 |

*8 long requests*

| request | tool calls | model calls | input tok | output tok | latency s | planner steps | planner notes |
|---|---|---|---|---|---|---|---|
| r1 | 6 / 6 | 4 / 16 | 6,551 / 22,597 | 325 / 1,573 | 7.3 / 34.2 | 5 | — |
| r2 | 8 / 9 | 6 / 18 | 12,703 / 28,755 | 479 / 1,732 | 9.4 / 36.2 | 5 | — |
| r3 | 9 / 5 | 3 / 17 | 7,233 / 23,015 | 479 / 2,171 | 23.5 / 42.1 | 5 | not-completed note, BibTeX removed |
| r4 | 8 / 5 | 4 / 17 | 7,752 / 22,445 | 454 / 1,685 | 13.7 / 40.9 | 5 | not-completed note |
| r5 | 8 / 7 | 5 / 16 | 10,090 / 22,665 | 476 / 2,014 | 11.7 / 45.3 | 5 | 1 guard step |
| r6 | 7 / 5 | 6 / 16 | 12,104 / 21,569 | 424 / 1,937 | 9.3 / 38.4 | 5 | — |
| r7 | 6 / 4 | 3 / 10 | 4,624 / 12,777 | 549 / 1,171 | 13.8 / 22.6 | 3 | — |
| r8 | 11 / 5 | 6 / 17 | 13,422 / 21,451 | 591 / 1,699 | 12.8 / 39.1 | 5 | not-completed note |
| **total loop** | 63 | 37 | 74,479 | 3,777 | 101.4 | 0 | stops 0 |
| **total planner** | 46 | 127 | 175,274 | 13,982 | 298.8 | 38 | stops 0 |


**Where planning is worse than the loop, and why (r3).** The request needs nine tool calls (three
searches, three author lists, three counts) plus one `format_citation`. The loop made them in three
model calls, issuing the three searches, then the three `get_paper` calls, then the three counts *in
parallel*, and answered every part (its only fault was writing the BibTeX itself). The planner's
first plan had five steps whose last two bundled several tools ("`get_paper` for each of the three
papers…", "`get_citation_count` for each … then `format_citation`"); its executor did one search in
step 1, and the replanner — told to prefer one tool call per step — unbundled the rest into
single-call steps, which exceeded the five-step budget: the five executions produced two author lists
and three search results, no counts and no entry. The writer then filled the count slot with
"approximate" figures (~70 000 / ~90 000 / ~7 000 against recorded 209 011 / 243 109 / 77 174) and a
BibTeX entry; the stripper removed the entry, and the appended note says that no step used
`get_citation_count` or `format_citation` — but the invented counts stay in the text, flagged, not
removed. Three things make planning worse here: a plan serialises calls the loop runs in parallel;
the "one tool call per step" rule that fixed run 1's fabrications makes a nine-call request
un-plannable in five steps; and the replanner, which sees only step results, cannot know what the
loop knows from one round — that all three ids were obtainable at once. r4 fails the same way (one
search after the abstract hop, Adam never located, APA written from memory with the wrong year).

**Run 1 → run 2.** The code changes removed the run-1 failure modes — no failed steps (5 → 0),
no verbatim retries, no invented author (r6's "Hinrich Schütze"), no hand-written BibTeX that
survives — but did not raise the planner's success: 3/8 → 3/8 on the long set (parts 29 → 31 of
40; score 3.25 → 3.38) and 8/10 → 8/10 on the short set. The loop went from 5/8 to 6/8 with *no*
code change between the runs (its run-1 r8 budget stop did not recur), which shows the run-to-run
variance of these systems at temperature 0 — tool results, cache state and the model's own
non-determinism — is about one request in eight, the same size as several differences one would
like to interpret. Grader flags on the planner's own reporting: the r3 note lists "check if any
author is on both" as not completed although that part *was* answered (the replanner's
`parts_pending` is the model's judgement); and on r8 the wording "Not completed within the step
budget" suggests the Christiano paper might be found with more steps, whereas it is not in the
collection — the note should distinguish "out of budget" from "cannot be satisfied" (Stage 10/12).

**Conclusion.** In this project, with these tools and a five-step budget, plan-then-execute costs
2.5× the input tokens and 3× the latency of the ReAct loop and does not outperform it: equal on the
short set with different failure modes, clearly worse on the long set (3/8 vs 6/8). Its wins are
real but isolated — q7 and q10 here, where the planner's explicit decomposition found what the
loop's single search missed; r8 in run 1, where it gave an honest partial answer while the loop hit
its budget — and its losses come from serialising cheap, parallelisable calls and from resolving
references across steps. The planner's enforced provenance (guard, stripper, note) kept every
BibTeX entry it delivered tool-produced, which the loop cannot guarantee (r3). This comparison
measures the two architectures as built — different prompts, budgets and step semantics — not the
idea of planning in isolation; the Stage 10 complexity router is the practical consequence: send
each request to the cheapest architecture that solves it, and keep the planner's provenance checks
for the loop too.

**Reflection.**

*What is the open-loop failure of a fixed plan, and how does the replanner address it?* A plan is
written before any tool has run, from the request alone. Executed as written, it never learns what
the steps found: "use the arXiv id found in step 1" runs even when step 1 found nothing or found a
different paper; a reference check that returns a mismatch does not change the steps that quote the
wrong year; a step that fails leaves every later step working on a missing premise. That is an open
loop — no feedback from results into the plan. The replanner closes it: after every step it re-reads
the request against the results, lists the parts still uncovered, and replaces the remaining steps
(revised when a result changed the situation, or none, finishing early — r7's four-step plan
finished after three because `check_citation` had already returned the corrected first author and
the id). Run 1 also showed what the replanner does not close: it checks that each *part* has a
result, not that the result is *true*. In r6 a step answered from memory and the replanner trusted
it, so the error travelled through two more parts. Closing that loop needs provenance (the guard,
the tool markers, the no-guess rule added after run 1) and, in Stage 11, a critic that reads the
answer against the sources.

*Why does `past_steps` need a reducer and `plan` does not?* Each executor run returns only its own
`(step, result)`; `operator.add` appends it to what is already there, so the replanner sees every
result so far. Without the reducer the default "last write wins" would keep only the most recent
pair and the plan would be revised with one result in view. `plan` is the opposite: the replanner
returns the *complete* list of what remains — shrunk, revised, or empty to stop — and the executor
only reads its head. Replacing the whole value is exactly what is wanted; with an append reducer old
and new plans would pile up, completed steps would run again, and `plan: []` could never end the
loop. The rule from Stage 2 still holds: a field that accumulates gets a reducer, a field that is
re-decided does not.

## Stage 10 — Hybrid architecture

**Limitation addressed.** Stages 1–9 built five ways to answer: one model call (Stage 1), a fixed
analyse–generate–review workflow (Stage 2), a ReAct loop with tools (Stage 5), retrieval with a
grounded answer (Stage 8) and plan-then-execute (Stage 9). Each stage's experiment showed where its
architecture pays and where it costs: the workflow lost to one call on short facts (3.4 vs 3.9 at 27×
the input tokens); the loop solved multi-step requests the one-round agent could not (5/10 vs 0/10) at 3.7× the tokens; retrieval grounded every explanation (14/14) where the loop cited 2/14; the planner
cost 2.5× the loop's tokens and did not beat it (3/8 vs 6/8). Until now the choice was made by the
Stage 3 intent router, which asks what the request is *about*; the question that decides cost and
success is how much the request *needs*: no paper fact (a greeting), an explanation an abstract can
ground, or a catalogue record or tool result. Stage 10 routes by that need and measures whether the
hybrid matches the best single architecture on each class while costing less than the most capable
one everywhere.

**Built.** `classify_complexity` (one structured-output call that returns the Stage 3 intent, kept
for the record, and a `complexity` level in {simple, predictable, complex}; `COMPLEXITY_GUIDE`
defines the three levels by the cheapest way to answer well, with the tie-breaks "unsure between
simple and predictable → predictable; between predictable and complex → complex"; a refused or
failed call falls back to complex), `route_by_complexity`, and three architecture builders over the
one `State`: `build_direct_graph` (one model call: the Stage 3 "other" answer node), `build_rag_graph`
(Stage 8 `retrieve → grounded_answer`), `build_agent_graph` (the Stage 5 loop with the six tools).
The direct and RAG graphs are compiled subgraphs added as nodes of the main graph; the loop is run by a
wrapper node (`make_run_agent`) with its own budget `AGENT_LIMIT = 12` (five tool rounds; a run that
overruns has made six model calls and six tool rounds when the limit trips, so a stopped run costs
one round more than it can use) that turns a budget stop into the budget message plus what the
tools had found (results that report `{"error": ...}` are left out), so `remember` always runs and
a thread never keeps an unanswered tool call. Because the loop's error no longer reaches the caller,
`scripts/inspect_graph.py` and `scripts/run_questions.py` read a budget stop from the message. The deployed graph is `load_profile → classify_complexity
→ {direct_answer | workflow | agent} → remember`; `build_graph(complex_route="planner")` puts the
Stage 9 planner on the complex route instead of the loop (Stage 9's data keeps it off by default).
`build_version(name)` builds the experiment's systems without memory nodes: direct, workflow, agent,
planner (one architecture each) and hybrid (classifier + the three defaults), so a single version
differs from the hybrid by exactly the classifier node. The Stage 2 workflow stays as `build_workflow()`
for its tests; the Stage 3 intent router and the `rag=` knob were removed (tests updated, reasons in
`eval/results/test_runs.md`). Subgraph semantics were measured before the design (stubs,
`tests/test_stage10.py`): a compiled loop added directly as a node runs under the parent's
`recursion_limit` with its own counter (six rounds under 14, more than the Stage 5 budget) and its
budget error aborts the run before `remember`; the direct and RAG subgraphs write their messages
back once but, as plain nodes, return their whole state as the parent's update, so the additive
`past_steps` channel doubled on every pass until they were given output schemas (`DirectOutput`,
`RagOutput`: `messages`, plus `retrieved_docs` for the RAG one); none of them checkpoints.

**Tests.** `tests/test_stage10.py`: the router's fallbacks and its one-call contract (stubbed
classifier), the hybrid wiring and the versions (each differs from the hybrid by exactly
`classify_complexity`; no memory node in any version), subgraphs never checkpoint, the agent budget
(five rounds succeed, the sixth returns the budget message with the tools' findings and no unanswered
call), the raw-node semantics the wrapper replaces, an offline end-to-end run of the deployed graph
whose thread survives a budget stop, the direct and RAG subgraphs writing back once and leaving
`past_steps` untouched, the budget note omitting failed tool results, the two scripts reporting a
budget stop inside the agent node (and not mistaking a parent-graph stop for it), and a live test
of the router (`classify_complexity` called directly) on three requests outside the measurement
set. Four older structural tests were
rewritten for the new wiring (Stage 5's loop edge on the loop builder; Stage 7's memory wiring around
the new nodes; Stage 8's concept route through "predictable"; Stage 9's planner route behind
`complex_route`). Whole suite after the change: see `eval/results/test_runs.md`.

### Experiment design (written before the runs)

**Request set.** `eval/stage10_requests.jsonl`: 30 requests, 10 per class, labelled by construction
(each written to need exactly what its class names) and with the expected facts written and verified
against the catalogue and the offline tools by two independent agents before any run. Seven items
reuse earlier texts (s01, c23, c24, c25, c28 and c29 from the Stage 3, 4, 5 and 9 sets; p17 from the
Stage 8 set); 23 are new. Two predictable items (p19 diffusion models, p20 Mamba) are outside the
corpus and test honest refusal; s02 and s09 succeed on either of two branches (a short email, or a
polite redirect; the conversion, or a redirect); s07 ("ablation study") is a boundary probe reported
separately. Citation-count items stay off 1406.2661 (the Semantic Scholar record the tool resolves
for it is wrong).

**Systems.** direct (one model call), workflow (retrieve → grounded answer), agent (the loop, six
tools, five rounds), hybrid (classifier + those three), all built by `build_version` without memory
nodes; the planner runs as a fifth system on the ten complex requests only (n = 10, outside the /30
totals). Same model (`gpt-4.1-mini`, temperature 0), same embedding model, same prompts as deployed.

**Protocol.** Offline tools (`ARXIV_LIVE=0`, `S2_LIVE=0`; the Semantic Scholar cache of 2026-12-13/14
is copied to `eval/results/stage10/counts_at_run.json` before the run), vector store warmed before
timing, fixed order direct → workflow → agent → hybrid → planner, one run per cell (the Stage 9
re-runs put run-to-run variance at about one request in eight, so differences of one request are
noise). Recorded per cell: answer, node path, tool calls (deduplicated by call id), the first 500
characters of every tool result, retrieved ids, predicted intent and level, model calls, tokens
(input, output, cached), embedding tokens (tiktoken), latency, cost at list prices of 2026-12-14
(gpt-4.1-mini $0.40 / $1.60 per million input / output tokens, embeddings $0.02 per million; the
cached-input discount is recorded, not applied), budget stop, error.

**Grading.** Three blind panels (one per class) of three graders each, prompts in
`eval/grading/stage10_grading_prompt.md`; rows carry the expected facts, the answer, the tool names,
the tool results and the retrieved ids, never the predicted level or the costs; systems as letters with
a seeded mapping. Success, content-only success, outcome (correct / honest cannot / wrong), score,
factual errors, unsupported claims and provenance gaps are kept separate, as in the corrected Stage 5
report.

**Classifier.** The guide may be tuned only on `eval/stage10_tuning_set.jsonl` (61 earlier labelled
requests not in the measurement set: 3 simple, 19 predictable, 39 complex, labels derived by the rule
recorded on each row) and on a development set of new boundary cases written and label-checked by two
agents. The headline classifier figure is the hybrid run's own predictions on the 30; accuracy on the
tuning and development sets is reported beside it, and the intent accuracy on the Stage 3 routing set
(20/20 before this stage) is re-measured because the two labels now come from one call.

**Hypotheses and thresholds (pre-registered).** A system *solves* a class when at least 9 of its 10
requests are majority-voted successes with no factual error.
H1 — on each class the hybrid is within one request of the best single system.
H2 — over the 30 requests the hybrid costs less than the agent, and on the simple and predictable
classes it costs at most 1.5× the direct and workflow systems respectively (the classifier call is
the overhead).
H3 — the workflow system fails the complex class mostly by honest refusal (outcome honest_cannot),
not by wrong answers; the direct system fails it mostly by unsupported claims.
H4 — the classifier places at least 27 of the 30 requests in their class and never sends a complex
request to simple.
Also reported: an oracle row (each request's best system; optimistically biased, since it picks after
seeing the grades) and a hybrid-with-perfect-routing row (the hybrid's own branch results re-routed by
the labels), which separate classifier mistakes from branch failures.

**Verification of the request set (before the runs).** Two agents checked every claim in the
`expected` fields against `data/papers.json`, the corpus files and the offline tools (one reading the
catalogue first, one running the tools first; workflow `wf_d826d8eb-612`). Both returned 25 ok,
4 imprecise, 1 wrong on the same rows: s07 overstated how many abstracts mention ablations (one,
Reflexion); p15 used "fixed-size", which the Sentence-BERT abstract does not say; c25 quoted the APA
string without its trailing period and URL; c30 named only the top three of a five-card lexical
result; and c29's part P4 — reused from Stage 9 — still expected the committed snapshot counts,
whereas the run reads the 2026-12-14 cache (177 405 and 18 966; same conclusion, ratio 9.35). All five
were corrected in the file before any run. The verifiers also flagged four labels as arguable: p17 and
p18 identify a paper (which the definition could call "finding papers") and p19 and p20 are out of
corpus (no abstract can ground them). They stay `predictable` — the guide's rule for a single paper
identified by its idea, and the request's surface form, which is all a router can see — and are
reported as boundary items in the misroute analysis. The development set for the classifier
(`eval/stage10_dev_boundary.jsonl`, 18 new boundary requests: 8 simple, 5 predictable, 5 complex)
was drafted by one agent and label-checked by a second from the definitions alone; 18/18 agreed.
The embedding and chat models are called live in every run; "offline" refers to the arXiv and
Semantic Scholar tools only.

**Classifier tuning (before the runs).** Three versions of `COMPLEXITY_GUIDE` were measured on the
tuning set (61 earlier requests, labels derived by rule, none in the measurement set) and, for the
final one, on the development set (18 new boundary requests). The intent label from the same call
stayed at 20/20 on the Stage 3 routing set in every version.

| guide | change | tuning set (61) | misroutes | dev set (18) |
|---|---|---|---|---|
| v1 | the definition as designed | 60/61 | 1 downward (ResNet authors + year → predictable) | — |
| v2 | + "who wrote a paper and when it came out are metadata, so complex even when the paper is named" | 58/61 | 3 upward ("which paper …?" identifications → complex) | — |
| v3 | + identification rule: a "which paper …?" answered by naming and explaining one paper is predictable; listing several papers is complex | 59/61 | 2 downward (ResNet again; "pre-2016 papers on deep generative models … like the GAN or VAE papers" → predictable) | 16/18, both upward (preprint vs camera-ready → predictable; BERT identified by description → complex) |

v3 is the deployed guide: it states the two rules the measurement set relies on (identification is
predictable, metadata is complex), and its misses on the development set are upward, which cost
tokens rather than answers. The ResNet item flipped between runs with the same clause present, so
single-run figures carry noise of one or two items; a three-repeat stability measurement of v3 on
the tuning set is reported with the results. Raw outputs: `eval/results/stage10/classifier_*.json`,
`intent_routing_*.json`.

**Amendment to the pre-registration (written after the runs; the change it records was made at
08:30–08:31 local time on 2026-12-14).** The paragraph above is the text committed in `5dbfc29` at
08:25, seven seconds before the first run started. While the single systems ran (direct 08:25–08:26,
workflow to 08:27, agent to 08:29) and the hybrid was running with v3 (to 08:32), a fourth guide, v4,
was written, measured once on the tuning set and once on the development set, and adopted as the
deployed guide on those two measurements; its three-repeat stability check finished at 08:37, after
the v4 hybrid run had started. v4 is committed as `6e0a27a` (`app/` otherwise identical to
`5dbfc29`). The planner ran at 08:32–08:34 and the hybrid was re-run with v4 at 08:35–08:37, after
the planner, which departs from the design's fixed run order. The v3 hybrid run is kept as
`hybrid_v3guide.jsonl` and graded separately as the replicate (Results).

| guide | change | tuning set (61) | three repeats | misroutes | dev set (18) |
|---|---|---|---|---|---|
| v3 (as above) | — | 59/61 | 59, 59, 59; 61/61 items stable | 2 downward | 16/18 |
| v4 | identification clause narrowed: the student describes the idea and wants that one paper named and explained → predictable; who wrote it, when, its id, or several papers on a topic or period → complex | 59/61 | 60, 59, 59; 60/61 items stable | 1–2 upward ("which paper …?" identifications → complex) | 17/18, 1 upward (BERT identified by description → complex) |

v4 was adopted because v3's two tuning-set misses are downward (a complex request sent to retrieval,
which cannot look anything up) and v4's are upward (an identification sent to the loop, which costs
tokens but answers); v4 is also best on the development set and sends nothing downward on either
set. The repeats show a classifier that is close to deterministic: v3 gave identical predictions on
all 61 items three times; across v4's four observations (the single run and the three repeats) two
items changed, the Sentence-BERT identification (missed in the single run, correct in all three
repeats) and the Mamba identification (predictable in the single run and the first repeat, complex in the other two), and the RAG identification
("which paper combines a pre-trained seq2seq model with a dense retriever over Wikipedia") went to
complex in every v4 run. The misses are properties of the wording, with noise of about one item per
run. Raw outputs: `classifier_tuning_v3_x3.json`, `classifier_tuning_v4.json`,
`classifier_tuning_v4_x3.json`, `classifier_dev_v4.json`, `intent_routing_v4.json`.

### Results

**As run.** Code: `app/` at commit `5dbfc29` for the direct, workflow, agent and planner runs and
the v3-guide hybrid run; `app/` at `6e0a27a` (`5dbfc29` plus the v4 `COMPLEXITY_GUIDE`, nothing
else) for the headline hybrid run and the v4 classifier measurements. Run order: direct, workflow,
agent, hybrid (v3), planner, hybrid (v4), 08:25–08:37 local time on 2026-12-14. Chat model
`gpt-4.1-mini` at temperature 0, embeddings `text-embedding-3-small`; arXiv and Semantic Scholar
offline (`ARXIV_LIVE=0`, `S2_LIVE=0`). `counts_at_run.json` is the citation cache as copied at the
start of the last run (08:35); every entry in it was retrieved before 03:17 that morning and an
offline run cannot change the cache, so it is the cache every run read (the harness now snapshots
once per output directory). List prices of 2026-12-14; the cached-input discount is ignored;
embedding tokens are counted for the workflow's `retrieve` node only (the `search_abstracts` tool also embeds its query, uncounted: 12 short queries in the loop's run and
one each in the planner's and the replicate's, under $0.00001 in total). One
run per system: `eval/results/stage10/{direct,workflow,agent,hybrid}.jsonl`, `planner.jsonl` on the
complex class, and `hybrid_v3guide.jsonl`, the first hybrid run, graded separately as the replicate.
Grading: three blind panels, one per class, three graders each (`claude-fable-5-1` under Claude
Code's workflow runtime; lenses strict-provenance, graduate-student, methodologist); systems shown
as letters drawn per panel (`scripts/prepare_grading.py`, seeds 21–23, sources in the order direct,
workflow, agent, hybrid, planner, on which the letters also depend); majority vote on success and
on content-only success, median score; factual errors, unsupported claims and provenance gaps are
counted per grader and reported as the median grader's count per row (the three graders' lists,
which word the same item differently, are kept in the grades files but are not counts). The graders
also saw the request set's `expected` and `notes` fields, including the design remarks on the
boundary items (s07: "a predictable prediction is a tolerable misroute"; p17, p18: "counted as a
boundary item"), which is an unblinded channel. Blinding hides the systems' names, not their kinds:
a grader must know which tools a row could use to judge provenance, so the prompt says how to
recognise each kind from its trace; the graders' closing statements show they identified the hybrid
by its mixed traces and, through byte-identical answers (13 of the hybrid's 30 answers are
identical to the single system's on the same branch at temperature 0), paired it with its branch's
single system. The letters therefore protect against name bias only. On the 13 identical-text rows
the hybrid and the single system received identical success votes and scores. The prompt and the
as-run details are in `eval/grading/stage10_grading_prompt.md`, the script as run in
`eval/grading/stage10_grading_workflow.js`, the aggregated grades in
`eval/results/stage10/grades_{simple,predictable,complex}.json` (and `*_v3hybrid.json` for the
replicate), and every table below is produced by `scripts/stage10_tables.py` into
`eval/results/stage10/tables.md`, which also holds a per-request table of tokens, latency and cost
for every cell (T6).

**Per class** (10 requests each; the planner was run on the complex class only; the replicate row is
the first hybrid run, with the v3 guide, graded separately. FE / UC / PG = factual errors /
unsupported claims / provenance gaps: the median grader's count per row, summed over the ten rows;
each grader lists the items in their own words, so the union of the three lists is not a count.
"Rows with FE" = rows where at least two graders listed a factual error.)

| class | system | verified success | content-only | outcomes correct / honest / wrong | mean score | FE / UC / PG | rows with FE | mean cost $ | mean input tok | mean output tok | median latency s | budget stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| simple | direct | 10/10 | 10/10 | 10 / 0 / 0 | 4.90 | 0 / 2 / 0 | 0 | 0.0001 | 53 | 66 | 1.8 | 0 |
| simple | workflow | 4/10 | 4/10 | 4 / 6 / 0 | 3.70 | 0 / 0 / 0 | 0 | 0.0004 | 725 | 48 | 1.3 | 0 |
| simple | agent | 10/10 | 10/10 | 10 / 0 / 0 | 4.90 | 0 / 1 / 0 | 0 | 0.0006 | 948 | 148 | 2.1 | 0 |
| simple | hybrid | 8/10 | 8/10 | 8 / 2 / 0 | 4.50 | 0 / 2 / 0 | 0 | 0.0004 | 838 | 63 | 3.0 | 0 |
| simple | hybrid (v3 guide, first run; replicate) | 7/10 | 7/10 | 8 / 2 / 0 | 4.40 | 0 / 1 / 0 | 0 | 0.0004 | 820 | 63 | 2.3 | 0 |
| predictable | direct | 0/10 | 8/10 | 9 / 0 / 1 | 3.10 | 1 / 5 / 10 | 1 | 0.0002 | 60 | 107 | 1.8 | 0 |
| predictable | workflow | 10/10 | 10/10 | 8 / 2 / 0 | 5.00 | 0 / 0 / 0 | 0 | 0.0005 | 762 | 100 | 1.9 | 0 |
| predictable | agent | 9/10 | 9/10 | 8 / 2 / 0 | 4.70 | 0 / 0 / 0 | 0 | 0.0024 | 5145 | 212 | 5.6 | 1 |
| predictable | hybrid | 10/10 | 10/10 | 8 / 2 / 0 | 5.00 | 0 / 0 / 0 | 0 | 0.0009 | 1749 | 122 | 4.0 | 0 |
| predictable | hybrid (v3 guide, first run; replicate) | 10/10 | 10/10 | 8 / 2 / 0 | 5.00 | 0 / 0 / 0 | 0 | 0.0007 | 1379 | 110 | 3.2 | 0 |
| complex | direct | 0/10 | 2/10 | 3 / 1 / 6 | 2.10 | 10 / 2 / 11 | 6 | 0.0002 | 68 | 84 | 1.8 | 0 |
| complex | workflow | 4/10 | 5/10 | 5 / 3 / 2 | 3.60 | 3 / 1 / 1 | 3 | 0.0005 | 820 | 80 | 1.9 | 0 |
| complex | agent | 9/10 | 9/10 | 10 / 0 / 0 | 4.80 | 0 / 0 / 0 | 0 | 0.0016 | 3459 | 146 | 3.4 | 0 |
| complex | hybrid | 9/10 | 10/10 | 10 / 0 / 0 | 4.90 | 0 / 0 / 1 | 0 | 0.0018 | 3844 | 158 | 4.4 | 0 |
| complex | planner | 9/10 | 9/10 | 10 / 0 / 0 | 4.80 | 0 / 0 / 0 | 0 | 0.0039 | 7774 | 525 | 14.9 | 0 |
| complex | hybrid (v3 guide, first run; replicate) | 9/10 | 9/10 | 9 / 0 / 1 | 4.80 | 0 / 0 / 0 | 0 | 0.0019 | 4084 | 164 | 5.6 | 0 |

The direct system solves the simple class (10/10) and nothing else. On predictable requests its
explanations are right eight times out of ten (one wrong year for the Bahdanau paper, one missing
stage of InstructGPT) but cite nothing, so none is verified; on complex requests it is wrong six
times out of ten, with ten distinct factual errors in the six wrong answers, each flagged by all three
graders (22 authors for Llama 2 against 68; Adam at
"approximately 70 000" citations against 177 405; invented co-authors for ReAct; an invented title
carrying Toolformer's arXiv id). The workflow solves the predictable class (10/10: every answer
grounded in and cited to a retrieved passage, both out-of-corpus questions declined) and fails six
of ten simple requests by declining general questions the collection does not cover (APA versus
BibTeX, what an ablation study is, inches to centimetres, the order of a paper's sections). On the
complex class it gives four verified successes and one content-only success (c25, an APA entry
assembled from a retrieved passage without the citation tool), three honest refusals (it has no
citation tool; one of them, c21, is itself false: "the collection does not cover 2106.09685", which
is LoRA) and two wrong answers (57 authors read off a 68-name passage; "no other Shazeer paper in
the collection" when retrieval had missed the Attention paper). The loop solves all three classes
(10, 9, 9) with no factual error and no provenance gap; its two misses are p19 (six searches on
diffusion models, then the step budget and a tool dump instead of the "not covered" verdict its own
results supported) and c30 (the semantic search returned Toolformer and Reflexion but not ReAct,
and the list was presented as complete). The planner matches the loop on the complex class (9/10,
the same c30 miss) at 2.4× the cost and 4.3× the median latency, as in Stage 9. The hybrid solves
the predictable and complex classes (10, 9) and not the simple one (8/10; 8/9 without s07, the
pre-registered boundary probe, which the hypotheses below report separately): s05 and s07 were
routed to the RAG branch, which declined them.

**Over the 30 requests.**

| system | verified success | content-only | mean score | total cost $ | mean cost $ | median latency s | budget stops |
|---|---|---|---|---|---|---|---|
| direct | 10/30 | 20/30 | 3.37 | 0.0048 | 0.0002 | 1.8 | 0 |
| workflow | 18/30 | 19/30 | 4.10 | 0.0129 | 0.0004 | 1.4 | 0 |
| agent | 28/30 | 28/30 | 4.80 | 0.0463 | 0.0015 | 3.9 | 1 |
| hybrid | 27/30 | 28/30 | 4.80 | 0.0312 | 0.0010 | 3.5 | 0 |
| hybrid (v3 guide, first run; replicate) | 26/30 | 26/30 | 4.73 | 0.0305 | 0.0010 | 3.6 | 0 |
| ORACLE: cheapest successful system per request, chosen after grading (optimistic; no classifier) | 30/30 | 30/30 | — | 0.0192 | 0.0006 | — | — |
| HYBRID WITH PERFECT ROUTING: the hybrid's own rows where it routed as labelled, the label's system + the classifier call where it did not | 29/30 | 30/30 | — | 0.0291 | 0.0010 | — | — |

Input / output tokens over the 30 requests, summed from the run files: direct 1 823 / 2 573; workflow 23 075 / 2 275; agent 95 524 / 5 057; hybrid 64 308 / 3 436; replicate 62 840 / 3 358.

Perfect-routing row: lost request(s) ['c29']. The other reading of that row (the single systems' runs re-routed by label, plus the classifier call on every request) gives 29/30 at $0.0296, losing ['c30']: the two readings differ only in which loop run the complex class is taken from.

Classifier overhead, measured on the 8 simple requests the hybrid routed to the direct branch (hybrid minus direct input tokens): 627 input tokens per request, about $0.00025, $0.0075 over the 30 (24% of the hybrid's total). The classifier's own output (a two-field structured object) is not separable from the answer-length difference between the two runs (hybrid minus direct output tokens on those rows: -11 to 12), so it is left out; at most about $0.00002 per request.

Planner on the 10 complex requests only: verified 9/10, content-only 9/10, mean score 4.80, mean cost $0.0039 (2.4× the loop), median latency 14.9 s (4.3× the loop).

![Stage 10: cost against requests solved](stage10_cost_vs_success.svg)

Cost per solved request: direct $0.00048, workflow $0.00072, hybrid $0.00116, loop $0.00165. The
two cheap figures are cheap because the requests those systems solve are the cheap ones. The oracle
row picks, after grading, the cheapest system that succeeded on each request (the workflow
14 times, the direct system 10, the loop 6); it is optimistic, since it uses the grades to
choose, and shows the headroom: 30/30 at 41% of the loop's cost, with no classifier. The
perfect-routing row is the pre-registered estimate: the hybrid's own rows where it routed as
labelled, and the label's single system plus the classifier's input tokens where it did not. It
gives 29/30 at $0.0291, so of the hybrid's three lost requests two (s05, s07) belong to the
classifier and one (c29) to the branch. Taking the complex class from the loop's own run instead
gives 29/30 at $0.0296 and loses c30 rather than c29: the two readings differ only in which run of
the loop they use, which is the run-to-run variance discussed below.

**Per request** (✓ verified success, ◐ content-only success, ✗ neither; "hybrid v3" is the
replicate; "hybrid vs its label's system" compares the headline hybrid with the single system its
label names).

| id | label | hybrid route | direct | workflow | agent | hybrid | planner | hybrid v3 | hybrid vs its label's system | note |
|---|---|---|---|---|---|---|---|---|---|---|
| s01 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| s02 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| s03 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✗ | tie |  |
| s04 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| s05 | simple | predictable | ✓ | ✗ | ✓ | ✗ | — | ✗ | loss | misroute → predictable, decided it |
| s06 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| s07 | simple | predictable (boundary probe) | ✓ | ✗ | ✓ | ✗ | — | ✗ | loss | misroute → predictable, decided it |
| s08 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| s09 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| s10 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| p11 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p12 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p13 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p14 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p15 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p16 | predictable | predictable | ✗ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p17 | predictable | predictable | ✗ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p18 | predictable | complex | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie | misroute → complex |
| p19 | predictable | predictable | ◐ | ✓ | ✗ | ✓ | — | ✓ | tie |  |
| p20 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| c21 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c22 | complex | complex | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c23 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c24 | complex | complex | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c25 | complex | complex | ✗ | ◐ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c26 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c27 | complex | complex | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c28 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c29 | complex | complex | ✗ | ✗ | ✓ | ◐ | ✓ | ✓ | loss | same branch, different run (variance) |
| c30 | complex | complex | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | win | same branch, different run (variance) |

**The classifier on the measured set.**

- v4 guide (headline run): 27/30 correct; predictable→complex: 1, simple→predictable: 2; downward misroutes 0
- v3 guide (first run, replicate): 28/30 correct; simple→predictable: 2; downward misroutes 0

The pre-registered threshold (27/30, no complex → simple) is met. None of the v4 misroutes is
downward (two simple → predictable, one predictable → complex); the v3 run (the replicate) made only
the two simple → predictable ones. From the repeats on the tuning set,
single-run accuracy varies by about one item between runs.

**What each misroute cost.**

| id | label → predicted | hybrid result | the label's system | cost hybrid $ | cost label's system $ | ratio | effect |
|---|---|---|---|---|---|---|---|
| s05 | simple → predictable | ✗ (honest_cannot) | ✓ (correct) | 0.00062 | 0.00019 | 3.3× | the misroute lost the request |
| s07 | simple → predictable | ✗ (honest_cannot) | ✓ (correct) | 0.00067 | 0.00009 | 7.1× | the misroute lost the request |
| p18 | predictable → complex | ✓ (correct) | ✓ (correct) | 0.00228 | 0.00042 | 5.4× | same outcome, upward (more cost) |

**Grader agreement** (the `_v3hybrid` panels are the replicate's).

- simple: 40/40 cells unanimous on success; mean score spread 0.00
- simple_v3hybrid: 9/10 cells unanimous on success; mean score spread 0.10
- predictable: 40/40 cells unanimous on success; mean score spread 0.23
- predictable_v3hybrid: 9/10 cells unanimous on success; mean score spread 0.10
- complex: 47/50 cells unanimous on success; mean score spread 0.12
- complex_v3hybrid: 10/10 cells unanimous on success; mean score spread 0.00

The three split cells are all workflow rows on the complex class: a BibTeX entry (c24), an APA
entry (c25) and a reference verdict (c27) assembled from a retrieved passage without the citation
tool. Two graders counted the passage as provenance and one did not (c25 the other way round); the
majority decides, and the disagreement is about the rubric's provenance rule, not the content.

**Pre-registered hypotheses** (verdicts as computed by `scripts/stage10_tables.py`).

- H1 (hybrid within one request of the best single system on each class): simple: hybrid 8/10 vs best single 10/10, predictable: hybrid 10/10 vs best single 10/10, complex: hybrid 9/10 vs best single 9/10 → fails. Without the pre-registered boundary probe(s) ['s07']: simple: 8/9 vs 9/9, predictable: 10/10 vs 10/10, complex: 9/10 vs 9/10 → holds.
- H2 (hybrid cheaper than the agent overall; ≤1.5× direct on simple and ≤1.5× workflow on predictable): total hybrid $0.0312 vs agent $0.0463 (yes); simple 3.44× (no); predictable 1.93× (no) → fails
- H3 (rule: "mostly" = more than half of the system's non-verified complex rows). Workflow: 6 non-verified rows, 3 honest refusals (outcomes over the ten: {'honest_cannot': 3, 'correct': 5, 'wrong': 2}) → fails. Direct: 10 non-verified rows, 2 with an unsupported claim by majority (outcomes: {'wrong': 6, 'honest_cannot': 1, 'correct': 3}) → fails. H3 → fails on both clauses.
- H4 (classifier ≥ 27/30, no complex → simple): 27/30, complex→simple 0 → holds

- H1 fails on the simple class (8 against 10) and holds on the other two (10 against 10; 9 against
  9). Both lost requests are the classifier's. One of them, s07, was pre-registered as a boundary
  probe to be "reported separately", with the remark that a predictable prediction would be "a
  tolerable misroute"; that judgement was wrong, because the RAG branch declined the question.
  Without s07 the simple class reads 8/9 against 9/9 and H1 holds; with it, as the table stands, H1
  fails. Both readings are given: the pre-registration asked for s07 to be reported separately, which the
  second reading does, but did not say whether H1 counts it.
- H2: its first clause holds (the hybrid costs 33% less than the loop over the 30); its class
  thresholds fail, 3.44× the direct system on simple and 1.93× the workflow on predictable against
  the 1.5× allowed. The thresholds assumed the classifier call would be small next to the branch it
  precedes. It is not: 627 input tokens, about $0.00025 (its few output tokens cannot be separated from the
  answer-length noise between two runs), against a direct answer of 53 input tokens ($0.00013 a
  request) and a workflow run of about 760; 24% of the hybrid's total cost is the classifier.
- H3 fails on both clauses (the rule, fixed after the runs because the pre-registration left
  "mostly" undefined: more than half of the system's non-verified rows on the class). The
  workflow's six non-verified complex rows are three honest refusals, two wrong answers and one
  content-only success: "mostly honest refusal" is not supported, and one of the honest-sounding
  refusals was false. The direct system fails the complex class by false facts (six wrong rows, ten
  distinct factual errors, each flagged by all three graders), not by unsupported claims (two rows
  by majority): with the catalogue as ground truth a memory answer is checkable, and it was mostly
  wrong. The prediction named the wrong category.
- H4 holds (27/30, no complex → simple).

By the pre-registered rule for "solves a class" (at least 9 of 10 majority-voted successes with no
factual error): the loop solves all three classes; the hybrid solves predictable and complex; the
workflow solves predictable; the direct system solves simple; the planner solves complex.

**Where the hybrid's cost goes.** Each hybrid row is the classifier call plus one branch. On the
simple class the classifier ($0.00025) is 58% of the row (the direct answer costs $0.00013); on the
predictable class 28%; on the complex class 14%. Over the 30 requests it is $0.0075 of
$0.0312. The call's prompt is the Stage 3 intent guide plus the complexity guide (about 470 tokens; the rest
of the 627 is the structured-output schema and the request itself),
and it returns the intent label as well, which Stage 10 keeps only for the record; dropping the
intent guide, or running the call on a smaller model, would remove most of the overhead. Neither
was measured here. A fourth, fixed-lookup branch for the single-lookup complex requests would not
pay either: on the 6 such requests (hops = 1) the loop used 2.0 model calls and 1.2 tool calls on
average, against the 2 model calls and 1 tool call a fixed path needs.

**Run-to-run variance, from the replicate.** The first hybrid run (v3 guide) was graded after the
headline panels, by three graders who saw it alone. It scores 26/30 at $0.0305 against the headline
run's 27/30 at $0.0312: 7, 10, 9 by class against 8, 10, 9. The two runs route one request
differently (p18: predictable under v3, complex under v4; both answered); of the 29 requests routed
the same way, 17 answers differ in wording at temperature 0 and three differ in verdict. Two are
the loop's: on c29 the headline run wrote the IEEE entry itself after five tool calls (content-only)
where both other runs called `format_citation`; on c30 the headline run used the lexical search
and found all three papers where the agent run and the replicate used the semantic search and
missed ReAct. The third, s03, is the graders': the two runs produced the identical text (the
assistant's generic description of what it can do), which the headline panel passed 3–0 with
scores of 4 and the replicate's panel failed 1–2 with scores of 4, 3, 3, for omitting the
tool-backed abilities the `expected` field lists. So the loop on the complex class has now been
observed three times (as the agent system and as the branch of each hybrid run), each time 9/10
but not the same nine (c29 ✓/◐/✓, c30 ✗/✓/✗), and the same answer text has received two different
verdicts once in 30. Differences of one request between systems, and of one request between
gradings, are within that variance; the hybrid's and the loop's complex results should be read as
equal, and the hybrid's overall result as 26–27 of 30 against the loop's 28.

### Conclusion: which version gives the best reliability for the cost?

The loop is the most reliable system (28/30; the only one that solves all three classes). The hybrid gives the best reliability for the cost: 27/30 (26/30 in the replicate run) at 67% of the
loop's cost, $0.00116 per solved request against $0.00165, and its three losses have different owners: two are routing
mistakes on simple requests (the perfect-routing row shows 29/30 at $0.0291, about the hybrid's own
cost) and one is the loop's own run-to-run variance. The direct and workflow systems are cheap and solve only their
own class, and the workflow's refusal policy makes it the wrong default for anything general. The
oracle (30/30 at 41% of the loop's cost) is the ceiling a better router could approach; it is
computed from the grades, so it is not a system. The deployed graph stays the hybrid, with the two
simple → predictable misroutes recorded as the first thing to fix: the guide's rule that
"questions about research practice, writing, citation-style rules or terminology" are simple did
not hold for "APA versus BibTeX" and "what is an ablation study", which the classifier read as
explanations an abstract could ground. For s05 the guide itself allows that reading: its clause
that "how two ideas differ" is predictable and its tie-break "unsure between simple and predictable
→ predictable" make the prediction rule-conformant, so that loss is a guide-design error rather
than a classifier error. The tuning set holds only 3 simple requests of 61, so this boundary was
the least tested one. Limits of the measurement: ten requests per class, one run per system (two for the hybrid), one
grading per run, with the replicate showing one request in 30 decided by the graders rather than
the system; a difference of one request is not a difference. The comparison also measures the
four systems as built, with their own prompts and budgets, not retrieval or the loop in isolation.

**Follow-up (15 December 2026, new measurement).** The course asks for each version to be run three times. The
four systems and the deployed final system were run three times each on these 30 requests on later code, graded by
one automated judge validated against the panels above (109/120 agreement, kappa 0.773). Results, hypotheses and
limits are in `notes/headline_experiment.md`. The single-run figures in this section are unchanged.

### Reflection (Stage 10)

**Where did the hybrid lose to a single architecture, and why?** To the direct system and to the
loop on the simple class (8 against 10). Two terminology questions, s05 ("the difference between APA
style and a BibTeX entry") and s07 ("what is an ablation study"), were classified predictable and
the RAG branch, instructed to answer only from retrieved passages, declined both. The guide lists
terminology under simple, but for s05 its own "how two ideas differ" clause and its "unsure →
predictable" tie-break make the prediction rule-conformant (a guide-design error); s07 is the
pre-registered boundary probe whose "tolerable misroute" judgement proved wrong (the probe did its
job). In both cases the abstracts it retrieved (3 for s05, 4 for s07) were unrelated, and for s07
the one abstract that mentions ablations was not among them. The loss is a routing mistake, in the
guide more than in the model, combined with a branch whose refusal policy is narrower than the
cheaper branch's; the predictable branch is not a superset of the simple one, so sending a request
"up" to it is not safe the way sending it up to the loop is (p18 went up to the loop and was
answered). The hybrid also lost c29 to the loop, by provenance rather than content: the same loop in
another run skipped `format_citation` and wrote the IEEE entry itself, which is variance, not
architecture. It did not lose on the predictable class (10/10, equal to the workflow and one more
than the loop, which hit its budget on p19) and tied the loop on the complex class (9/10, one win
and one loss that are two runs of the same branch).

**What does a misroute cost in each direction?** Upward into the loop (p18, predictable → complex,
measured): 5.4× the workflow's cost ($0.00228 against $0.00042), the same outcome, grounded through
`get_paper` instead of retrieval. Sideways into the RAG branch (s05, s07, simple → predictable,
measured): 3–7× the direct cost and the request lost, because that branch refuses what the corpus
does not cover. Downward (complex → predictable or → simple): none occurred in the headline run,
and the single-system cells measure what it would cost. A complex request on the direct branch
gets a confident wrong answer six times in ten (wrong counts, invented authors, an invented title)
at about a tenth of the loop's cost, the most expensive outcome for the student because it reads as
an answer; on the workflow branch it gets an honest refusal three times, one of them false, and a
wrong answer twice, at about a quarter of the loop's cost. So an upward misroute costs money and keeps the answer; a downward misroute
saves money and loses the answer, and on the no-tool branch replaces it with a plausible false one.
That asymmetry is why the guide's tie-breaks go upward ("unsure between predictable and complex →
complex") and why the classifier was tuned on two criteria, accuracy and zero downward misroutes,
rather than accuracy alone; the classifier's own cost (24% of the hybrid's total) is the price
of avoiding the downward direction. The exception found here is the sideways case: a cheaper
branch that refuses is a loss as much as a wrong answer, so "unsure between simple and predictable
→ predictable" is the tie-break to revisit.
