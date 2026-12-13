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
