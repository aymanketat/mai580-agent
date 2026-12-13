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
