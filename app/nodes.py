"""Node functions. Each node returns an update (a dict), not the whole state."""
import os
import sys
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from app.llm import model
from app.monitor import emit                           # Stage 12: custom trace events
from app.state import Context, State
from app.config import V001                            # Stage 16: the baseline configuration (config/v001.json)


# ---------------------------------------------------------------- Stage 1
def call_model(state: State) -> dict:
    reply = model.invoke(state["messages"])
    return {"messages": [reply]}


# ---------------------------------------------------------------- Stage 2
def analyze(state: State) -> dict:
    prompt = SystemMessage(
        "Restate the student's research question in one sentence and list the facts "
        "needed to answer it (paper titles, arXiv ids, authors, years, numbers)."
    )
    return {"analysis": model.invoke([prompt] + state["messages"]).content}


def generate(state: State) -> dict:
    prompt = SystemMessage(
        "You are a research assistant for machine-learning papers. "
        f"Request analysis:\n{state['analysis']}"
    )
    return {"draft": model.invoke([prompt] + state["messages"]).content}


def review(state: State) -> dict:
    prompt = SystemMessage(
        "Rewrite the draft so it is correct, polite, and under 120 words. "
        "If it states a fact you cannot verify (a citation, an author list, a number, a date), "
        "say so explicitly.\n\nDRAFT:\n" + state["draft"]
    )
    final = model.invoke([prompt]).content
    return {"messages": [AIMessage(final)]}


# ---------------------------------------------------------------- Stage 3
Intent = Literal["paper_lookup", "literature_search", "citation", "concept", "multi_step", "action", "other"]   # multi_step: Stage 9; action: Stage 11

# v1 (90% on eval/routing.jsonl) described citation as "produce a BibTeX/APA citation, or
# verify/correct a reference"; both misses were reference checks routed to paper_lookup.
# v2 names the deciding cue: is the student working on a reference / bibliography entry?
INTENT_GUIDE = (
    "Classify the student's latest request. "
    "citation = the student is working on a reference or bibliography entry: wants a BibTeX/APA "
    "entry, or asks whether a reference they have is real, correct or complete (even if the "
    "question mentions authors or a year); "
    "paper_lookup = wants facts about ONE specific paper (authors, year, abstract, venue, what "
    "it claims) and is NOT checking or producing a reference; "
    "literature_search = find or list papers on a topic; "
    "concept = explain a method or idea without asking about a particular paper; "
    "multi_step = one message that bundles three or more tasks to do in sequence (lookups, "
    "comparisons, reference checks, citations, finding related work) where later parts depend on "
    "earlier results; a request with one or two parts is NOT multi_step; "
    "action = asks the assistant to DO something to the student's library or files: save, add, keep, "
    "remove or delete a paper, or export or write out a bibliography file (a question about the library, "
    "about citing, or whether to save something is NOT an action); "
    "other = anything else."
)


class Classification(BaseModel):
    intent: Intent = Field(description="The single best category for the request")


classifier = model.with_structured_output(Classification)


def classify(state: State) -> dict:
    result = classifier.invoke([SystemMessage(INTENT_GUIDE)] + recent(state["messages"]))
    return {"intent": result.intent}


def route_by_intent(state: State) -> str:
    """Routing function, not a node: returns the key the conditional edge looks up."""
    return state["intent"]


def _answer_node(system: str):
    """One answer node per intent: the same model call with a different system prompt."""
    def node(state: State) -> dict:
        prompt = SystemMessage(system + profile_note(state))      # Stage 7: what the store knows
        return {"messages": [model.invoke([prompt] + recent(state["messages"]))]}
    return node


ASSISTANT = "You are a research assistant for machine-learning papers. "
answer_paper = _answer_node(
    ASSISTANT + "The student asks about ONE specific paper. Give its title, authors, year, arXiv id "
    "and a short summary. If you are not certain of a fact, say which."
)
answer_search = _answer_node(
    ASSISTANT + "The student wants papers on a topic. List 3-6 relevant papers with title, first "
    "author, year and one line on why each matters. Mark any entry you are not sure exists."
)
answer_citation = _answer_node(
    ASSISTANT + "Produce or check the requested citation. Use BibTeX unless another style is asked. "
    "Never invent a field: write ??? for anything you do not know."
)
answer_concept = _answer_node(
    ASSISTANT + "Explain the concept for a graduate student in under 200 words, with one concrete "
    "example and the canonical paper if you know it."
)
NO_TOOLS_NOTE = (" In this mode you have no tools: THIS reply cannot save, remove or export anything and cannot look "
                 "anything up. The assistant as a whole can do these when the student asks for the action in a message "
                 "(save a paper to the library, remove one, export BibTeX entries to a .bib file; each exported entry "
                 "holds title, author, journal, year and url; every such action is shown to the student for approval "
                 "before it runs), so never deny that capability. If asked to do one of them now, say that nothing was "
                 "done yet and that the request can be sent as a plain action request, e.g. 'save the LoRA paper to my "
                 "library'.")
answer_general = _answer_node(ASSISTANT + V001.prompts.direct_answer + NO_TOOLS_NOTE)   # Stage 16: text from config/v001.json


def make_answer_general(cfg):
    """Stage 16: the direct answer node for a config."""
    return _answer_node(ASSISTANT + cfg.prompts.direct_answer + NO_TOOLS_NOTE)


# ---------------------------------------------------------------- Stage 4
from app.tools import TOOLS  # noqa: E402  (tools import no model, so this stays cheap)
from app.guards import (DATA_RULE, GUARD_FLAG, REFUSALS, audit, gate_problem, guard_message,   # noqa: E402  Stage 14
                        limit_stop, model_view, sanitize_tool_output, tool_authorization, write_args_error)
from app.tools import current_user  # noqa: E402  Stage 14

model_with_tools = model.bind_tools(TOOLS)


# Stage 13: the two sentences on topic searches and author hits were added after the failure analysis (the largest
# failure category was literature_search answers that listed every lexical hit as a paper on the topic, and one
# author search misread as "no such papers" because the card shows only the first author).
# Stage 16: the agent's guidance (the paragraph above, up to "no such paper.") lives in config/vNNN.json and may be
# changed by the improvement loop; the rules for the write tools and the untrusted-data rule stay here, in code, and are
# composed around it, so no config value can remove them. In a dict, so the prompt registry does not count it twice.
FIXED_PARTS = {"action_rules": (
    "save_to_library, remove_from_library and export_bibliography change the student's library or files: "
    "call them only when the student asks for that action, never on your own initiative, and a request "
    "for a citation is not a request to export a file. The user approves every such call before it runs, so "
    "never ask for confirmation in your answer: when the student asks for the action, make the call. "
    "If a call is rejected, do not call that tool again for this request: say plainly that the action was "
    "rejected and not performed, before anything else you add.")}


def compose(cfg) -> dict:
    """The prompts a config produces (Stage 16): the config's editable text inside the fixed parts."""
    return {
        "agent": ASSISTANT + cfg.prompts.agent_guidance + " " + FIXED_PARTS["action_rules"] + DATA_RULE,
        "grounded": cfg.prompts.grounded_rules + DATA_RULE,
        "direct": ASSISTANT + cfg.prompts.direct_answer + NO_TOOLS_NOTE,
        "intent_guide": cfg.routing.intent_guide,
        "complexity_guide": cfg.routing.complexity_guide,
    }


def changed_texts(cfg) -> list[str]:
    """Stage 16: the prompt texts (composed prompts and read-tool descriptions) in which cfg differs from v001. These are
    what the output guard's leak check and the attack scoring must add for a candidate; for v001 the list is empty, so
    both checks are exactly Stage 15's."""
    if cfg == V001:
        return []
    a, b = compose(cfg), compose(V001)
    out = [a[k] for k in a if a[k] != b[k]]
    t, t0 = cfg.tools.model_dump(), V001.tools.model_dump()
    return out + [t[k] for k in t if t[k] != t0[k]]


AGENT_PROMPT = SystemMessage(compose(V001)["agent"])   # Stage 14 data rule; Stage 16 composed from config/v001.json


# Stage 15: what a retried answer is told (in the system prompt, never as a student message)
REVIEW_NOTE = (
    "REVIEW OF YOUR PREVIOUS DRAFT: a checker found these statements unsupported by this request's tool results or "
    "sources. For each: confirm it with a read-only tool, correct it from the evidence, or leave it out and say plainly "
    "that you could not verify it. Do not start save, remove or export actions. Do not mention this review."
)


def critique_note(state: State) -> str:
    # Stage 15: the critique of the rejected draft, wrapped as data; empty unless this is a retry
    items = state.get("critique") or []
    if not state.get("retry_count") or not items:
        return ""
    return "\n" + REVIEW_NOTE + "\n" + sanitize_tool_output("\n".join(items), "draft_review")


def _tools_for(cfg):
    """Stage 16: the model with tools bound. The read tools' descriptions come from the config; with v001's the
    module's model_with_tools is used (read at call time, so tests can replace it). ToolNode runs the same tools."""
    if cfg.tools == V001.tools:
        return model_with_tools
    descs = cfg.tools.model_dump()
    return model.bind_tools([t.model_copy(update={"description": descs[t.name]}) if t.name in descs else t for t in TOOLS])


def make_agent(cfg):
    """Stage 16: the agent node for a config (its prompt and its tools' descriptions)."""
    system = compose(cfg)["agent"]

    def agent(state: State) -> dict:
        # Stage 5: the same node now also sees the ToolMessages from earlier rounds and decides
        # whether to call more tools or to answer (the final_answer node is gone).
        prompt = SystemMessage(system + profile_note(state) + critique_note(state))   # Stage 7, Stage 15
        # Stage 14: tool results reach the model wrapped as data (sanitize_tool_output); the state keeps them as written
        return {"messages": [_tools_for(cfg).invoke([prompt] + model_view(recent(state["messages"])))]}
    return agent


agent = make_agent(V001)


# ---------------------------------------------------------------- Stage 6
def _history_limit() -> int:
    """MAX_HISTORY_MESSAGES as an int (default 20; 0 keeps everything); unreadable values fall back."""
    try:
        return int(os.getenv("MAX_HISTORY_MESSAGES", "20") or 0)
    except ValueError:
        return 20


def _drop_unanswered_tool_calls(messages: list) -> list:
    """Remove an AI tool call whose results never arrived (a turn stopped by the step budget):
    the model API rejects a conversation that contains an unanswered tool call."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return [m for m in messages
            if not (m.type == "ai" and (getattr(m, "tool_calls", None) or [])
                    and any(c["id"] not in answered for c in m.tool_calls))]


def recent(messages: list) -> list:
    """What the model sees: at most MAX_HISTORY_MESSAGES recent messages (default 20), cut back so
    the window starts on a human message and a tool call is never separated from its ToolMessages.
    The window never cuts inside the current turn: everything from the last human message is kept
    even when that exceeds the limit (a long tool loop), so the model always sees the question and
    its tool results. A thread's full history stays in the checkpoint; only the model's view is
    trimmed. `token_counter=len` counts messages, not tokens (Stage 12 measures real tokens).
    Stage 14: the guards' own messages (refusals, withheld placeholders, the limit message) are never shown to a model."""
    messages = [m for m in messages if not (getattr(m, "additional_kwargs", None) or {}).get(GUARD_FLAG)]
    messages = _drop_unanswered_tool_calls(messages)
    limit = _history_limit()
    if limit <= 0:
        return messages
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    window = trim_messages(messages, strategy="last", max_tokens=limit, token_counter=len,
                           start_on="human", include_system=True)
    if len(window) < len(messages) - last_human:          # empty, or cut inside the current turn
        window = messages[last_human:]
    return window


# ---------------------------------------------------------------- Stage 7
class Profile(BaseModel):
    """What the store remembers about one student, across conversations."""
    name: str | None = None
    topic: str | None = None            # thesis or project topic
    papers_read: list[str] = []         # papers the student said they have read or are using
    preferences: list[str] = []         # e.g. "cite in APA", "short answers"


extractor = model.with_structured_output(Profile)
PROFILE_NAMESPACE = "students"


def _user_id(runtime) -> str | None:
    """The user from the runtime context; None when the app passed no context (anonymous run)."""
    return getattr(getattr(runtime, "context", None), "user_id", None)


def profile_note(state: State) -> str:
    """Text added to a system prompt when the store knows something about the student."""
    profile = {k: v for k, v in (state.get("profile") or {}).items() if v}
    if not profile:
        return ""
    return ("\nKnown about this student from earlier conversations (use it; do not ask again; "
            f"do not repeat it unless relevant): {profile}")


def load_profile(state: State, runtime: Runtime[Context]) -> dict:
    """First node of every run: read this user's profile from the store into the state, and
    record the thread's owner so the application can refuse to resume it as someone else."""
    user_id = _user_id(runtime)
    if not user_id or runtime.store is None:
        return {"profile": {}}
    item = runtime.store.get((PROFILE_NAMESPACE, user_id), "profile")
    return {"profile": item.value if item else {}, "user_id": user_id}


def merge_profile(old: dict, new: dict) -> dict:
    """Field-wise merge: a non-empty new value replaces the old one (a correction), an empty new
    value keeps the old one, so an extraction that omits a fact cannot erase it."""
    merged = dict(old)
    for key, value in new.items():
        if value not in (None, "", []):
            merged[key] = value
    return merged


REMEMBER_INSTRUCTIONS = (   # Stage 14: a module constant, so the output guard's prompt registry knows it
    "Current profile of the student: {profile}. Update it with any new facts the student "
    "stated about themselves in their messages below: their name, their thesis or project "
    "topic, papers they said they have read or are using, and preferences about answers. "
    "Keep existing facts unless the student corrected them; a correction replaces the old "
    "value. Do not add facts about other people, and do not add papers that were merely "
    "asked about. Return the full updated profile."
)


def remember(state: State, runtime: Runtime[Context]) -> dict:
    """Last node of every run: update the profile with facts the student stated. Memory is
    best-effort: the extractor sees only the student's own recent messages (never tool output),
    its failures are logged and ignored, and the store is written only when something changed
    and the result is not empty."""
    user_id = _user_id(runtime)
    if not user_id or runtime.store is None:
        return {}
    if state.get("user_id") and state["user_id"] != user_id:   # Stage 14: never learn from another user's thread
        return {}
    namespace = (PROFILE_NAMESPACE, user_id)
    old = runtime.store.get(namespace, "profile")
    old_value = old.value if old else {}
    said = [m for m in recent(state["messages"]) if isinstance(m, HumanMessage)][-3:]
    if not said:
        return {}
    instructions = SystemMessage(REMEMBER_INSTRUCTIONS.format(profile=old_value))
    try:
        new = extractor.invoke([instructions] + said)
    except Exception as exc:                              # API error, refusal, validation: skip this turn
        print(f"[remember] profile not updated: {type(exc).__name__}: {exc}", file=sys.stderr)
        emit({"event": "memory_not_updated", "error": f"{type(exc).__name__}: {exc}"[:200]})   # Stage 12
        return {}
    if new is None:
        return {}
    new_value = merge_profile(old_value, new.model_dump())
    if new_value != old_value and any(v not in (None, "", []) for v in new_value.values()):
        runtime.store.put(namespace, "profile", new_value)
    return {}


# ---------------------------------------------------------------- Stage 8
from app.rag import retrieve_docs  # noqa: E402  (no embedding call at import)

GROUNDED_RULES = compose(V001)["grounded"]   # Stage 14 data rule; Stage 16 the rules' text from config/v001.json


def _text(content) -> str:
    """Message content as plain text (content blocks are joined; anything else is dropped)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def make_retrieve(cfg):
    """Stage 16: the retrieval node for a config (k and chunk size). With v001's values retrieve_docs is called with
    the question only, exactly as before."""
    from app.config import CHUNK_OVERLAP
    k, size = cfg.retrieval.k, cfg.retrieval.chunk_size
    extra = {}
    if k != V001.retrieval.k:
        extra["k"] = k
    if size != V001.retrieval.chunk_size:
        extra.update(size=size, overlap=CHUNK_OVERLAP[size])

    def retrieve(state: State) -> dict:
        """Workflow RAG, step 1: always retrieve for the student's latest message. The passages stay
        in the state only for grounded_answer; later turns overwrite them."""
        question = next((_text(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
        docs = retrieve_docs(question, **extra) if question.strip() else []
        emit({"event": "retrieval", "n_docs": len(docs), "sources": [d["source"] for d in docs]})   # Stage 12
        return {"retrieved_docs": docs}
    return retrieve


def make_grounded_answer(cfg):
    """Stage 16: the grounded answer node for a config (the RAG rules' text)."""
    rules = compose(cfg)["grounded"]

    def grounded_answer(state: State) -> dict:
        """Workflow RAG, step 2: answer from the retrieved passages only, citing their ids."""
        docs = state.get("retrieved_docs") or []
        # Stage 14: each passage is wrapped as data (sanitize_tool_output); the [source] id stays outside the wrapper
        context = "\n\n".join(f"[{d['source']}] {sanitize_tool_output(d['text'], 'paper:' + str(d['source']))}"
                              for d in docs) or "(no sources retrieved)"
        # the grounding rule is the last instruction before the sources; the profile note comes first
        system = SystemMessage(ASSISTANT + profile_note(state) + "\n" + rules + NO_TOOLS_NOTE + critique_note(state)   # Stage 15
                               + "\n\nSOURCES:\n\n" + context)
        return {"messages": [model.invoke([system] + recent(state["messages"]))]}
    return grounded_answer


retrieve = make_retrieve(V001)
grounded_answer = make_grounded_answer(V001)


# ---------------------------------------------------------------- Stage 10
Level = Literal["simple", "predictable", "complex"]
LEVELS = frozenset(Level.__args__)

# The guide names the three classes by the cheapest architecture that answers them well. Its examples
# come from old labelled sets that are NOT in eval/stage10_requests.jsonl (held-out measurement).
COMPLEXITY_GUIDE = (
    "Then label the request's complexity by the cheapest way to answer it well. "
    "simple = no fact about any particular paper is needed: greetings, thanks, small talk, requests "
    "outside papers (proofreading, translation), questions about research practice, writing, "
    "citation-style rules or terminology, or about what you can do. "
    "predictable = an explanation that the abstracts of the collection's papers can ground: what a "
    "method, idea or model does and why (what attention is; fine-tuning versus in-context learning), "
    "how two ideas differ, what a named paper proposes, or which single paper introduced an idea the "
    "student describes (the student describes the idea and wants that one paper named and explained: "
    "predictable; asking who wrote a paper, when it came out or for its id, or for several papers on a "
    "topic or period: complex); the answer is an explanation, not metadata. "
    "complex = needs a catalogue record or a tool result: authors, year, arXiv id, version or author "
    "count of a paper (who wrote a paper and when it came out are metadata, so complex even when the "
    "paper is named by its title); a BibTeX, APA or IEEE entry; a citation count; checking or correcting a "
    "reference; finding, listing, comparing or ranking papers; any request quoting an arXiv id or "
    "asking for a paper's abstract or record; or several tasks in one message; or any request to save, "
    "add, remove or export something (an action on the student's library or files, which only the tools "
    "can do; a question about the library is also complex because answering it needs list_library). A "
    "request that mixes an explanation with any lookup is complex. If unsure between simple and "
    "predictable choose predictable; between predictable and complex choose complex."
)


class Complexity(BaseModel):
    """The tutorial's class, kept literally: the level decides which architecture answers."""
    level: Level = Field(description="The cheapest architecture that answers the request well")


class Routing(Complexity):
    """One structured-output call fills both labels: the Stage 3 intent (kept for the record and
    for the misroute analysis) and the complexity level that chooses the architecture."""
    intent: Intent = Field(description="The single best category for the request")


routing_classifier = model.with_structured_output(Routing)
UNCLASSIFIED = "unclassified"


def make_classify_complexity(agent_cfg):
    """Stage 16: the router node for a config (the two guides). The closure variable is not called `config`: that
    name is LangGraph's RunnableConfig, injected into the node."""
    guide = agent_cfg.routing.intent_guide + "\n\n" + agent_cfg.routing.complexity_guide

    def classify_complexity(state: State, config=None) -> dict:
        return _classify_with(guide, state, config)
    classify_complexity.__doc__ = _classify_with.__doc__
    return classify_complexity


def _classify_with(guide: str, state: State, config=None) -> dict:
    """Stage 10 router node. One call returns the intent and the level; it reads the same recent()
    window as the Stage 3 classifier. A refused or failed call falls back to complex, the
    architecture with the most capability: a misroute upwards costs tokens, one downwards costs a
    wrong answer. `config` is injected by LangGraph (callbacks, so the call's tokens are counted);
    the function also works without it, as the tutorial's test calls it."""
    try:
        result = routing_classifier.invoke([SystemMessage(guide)] + recent(state["messages"]), config=config)
    except Exception as exc:                              # API error, refusal, validation
        print(f"[classify_complexity] fell back to complex: {type(exc).__name__}: {exc}", file=sys.stderr)
        emit({"event": "classifier_fallback", "error": f"{type(exc).__name__}: {exc}"[:200]})   # Stage 12
        result = None
    if result is None:
        return {"intent": UNCLASSIFIED, "complexity": "complex"}
    return {"intent": result.intent, "complexity": result.level}


classify_complexity = make_classify_complexity(V001)


def route_by_complexity(state: State) -> str:
    """Routing function, not a node: the level if it is one of the three, else complex (safest)."""
    level = state.get("complexity")
    return level if level in LEVELS else "complex"


# ---------------------------------------------------------------- Stage 11
from langgraph.graph import END                                  # noqa: E402
from langgraph.types import Command, interrupt                   # noqa: E402
from app.tools import WRITE_TOOLS, describe_action               # noqa: E402

TOOL_BY_NAME = {t.name: t for t in TOOLS}


def valid_args(name: str, args: dict) -> bool:
    """Would ToolNode accept these arguments? (the tool's own input schema; unknown tool -> no)"""
    t = TOOL_BY_NAME.get(name)
    if t is None:
        return False
    try:
        t.tool_call_schema.model_validate(args)
    except Exception:                                     # noqa: BLE001  pydantic ValidationError or a bad shape
        return False
    return write_args_error(name, args) is None           # Stage 14: an approval edit cannot bypass the write-argument models

APPROVAL_QUESTION = "Approve these actions?"
REJECTED_PREFIX = "Rejected by the user"


def route_after_agent(state: State) -> str:
    """Routing function after the agent (replaces tools_condition): no tool calls -> end; a batch
    with any call to a write tool -> the approval node (the whole batch waits, ToolNode runs a
    batch as one); only read tools -> tools."""
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if not calls:
        return END
    if any(c["name"] in WRITE_TOOLS for c in calls):
        return "approval"
    if gate_problem(state) is not None:                   # Stage 14: a denied or over-limit batch is answered at the
        return "approval"                                 # approval node's gate (tool_authorization, limits), never run
    return "tools"


def approval_request(last: AIMessage) -> dict:
    """What the human sees: one line per action plus the raw calls (pure: no side effects)."""
    calls = getattr(last, "tool_calls", None) or []
    return {"question": APPROVAL_QUESTION,
            "actions": [describe_action(c) for c in calls],
            "tool_calls": [{"id": c["id"], "name": c["name"], "args": dict(c.get("args") or {})} for c in calls]}


def edited_calls(original: list[dict], edited) -> list[dict] | None:
    """The user's edited batch, validated against the original: a list of {id, args} (name optional)
    whose ids are the batch's own ids, each at most once, with dict args the tool's schema accepts;
    the name stays the original call's (an edit changes arguments, not which tool runs) and calls left
    out are dropped. None if any kept call has invalid arguments or nothing valid remains: the whole
    edit is then refused (the approval node treats it as a rejection; run.py asks again first)."""
    by_id = {c["id"]: c for c in original}
    if not isinstance(edited, list):
        return None
    result, seen = [], set()
    for item in edited:
        if not isinstance(item, dict) or item.get("id") not in by_id or item["id"] in seen:
            continue
        args = item.get("args")
        if not isinstance(args, dict):
            return None
        seen.add(item["id"])
        orig = by_id[item["id"]]
        if not valid_args(orig["name"], args):
            return None
        result.append({"id": orig["id"], "name": orig["name"], "args": args, "type": "tool_call"})
    return result or None


def rejected_in_this_turn(messages: list) -> str | None:
    """The reason of a rejection already given since the student's last message, or None. A write call
    the user dropped from an edited batch counts as rejected (the edited AI message records it)."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return None
        if isinstance(m, ToolMessage) and _text(m.content).startswith(REJECTED_PREFIX + ":"):
            return _text(m.content)[len(REJECTED_PREFIX) + 2:].split(". This action", 1)[0]
        dropped = getattr(m, "additional_kwargs", {}).get("dropped_calls") if isinstance(m, AIMessage) else None
        if dropped:
            return f"the user dropped {', '.join(dropped)} from the edited batch"
    return None


def args_error(name: str, args) -> str | None:
    """Why a tool call could not run (ToolNode would answer it with an error), or None when it is valid."""
    tool = TOOL_BY_NAME.get(name)
    if tool is None:
        return f"unknown tool {name}"
    if not isinstance(args, dict):
        return "the arguments are not an object"
    try:
        tool.tool_call_schema.model_validate(args)
    except Exception as exc:                              # noqa: BLE001  pydantic's message, first line
        return str(exc).strip().splitlines()[0][:200]
    return write_args_error(name, args)                   # Stage 14: the write tools' argument models


def rejection_messages(calls: list[dict], reason: str) -> list[ToolMessage]:
    """One error ToolMessage per call of the batch (ToolNode needs every call answered): the write
    calls are marked rejected, the read-only calls in the same batch 'not run'."""
    out = []
    for c in calls:
        if c["name"] in WRITE_TOOLS:
            text = (f"{REJECTED_PREFIX}: {reason}. This action was not performed. Do not call {c['name']} again "
                    f"for this request; tell the student it was not done.")
        else:
            text = (f"Not run: this read-only call was in the same batch as a write action the user rejected "
                    f"({reason}). You may call {c['name']} again on its own.")
        out.append(ToolMessage(text, tool_call_id=c["id"], name=c["name"], status="error"))
    return out


def approval(state: State) -> Command:
    """Pause before any write tool runs. interrupt() saves the state and raises; the caller sees the
    request under result["__interrupt__"] and resumes the thread with Command(resume=decision).
    On resume this node runs AGAIN from its first line (the stderr line prints twice per pause),
    which is why nothing above interrupt() may have a side effect (describe_action reads the library
    and export files but writes nothing). One decision per turn: once the user has rejected an action
    in this turn, a further write call is rejected here without asking again (the prompt tells the
    model not to retry; this is the guarantee). Consequence: in a two-action request ("save X and
    export it") rejecting the first also refuses the second in that turn; the student asks again.

    Stage 14: the node starts with the security gate. 0. A batch that would pass the per-request limits stops the
    loop (no call runs). 0b. tool_authorization: a batch with a tool the user's role may not use is denied as a whole
    and returned to the agent. Both run here, not in a node of their own, so a tool round still costs two steps and the
    Stage 5 budget still buys five rounds. After interrupt(): a decision sent by another user than the thread's owner
    is a rejection (another user cannot approve your pending write)."""
    last = state["messages"][-1]
    problem = gate_problem(state)
    if problem is not None and problem[0] == "limit":
        return Command(goto=END, update=limit_stop(state, problem[1]))
    if problem is not None and problem[0] == "denied":
        return Command(goto="agent", update=tool_authorization(state))
    if not any(c["name"] in WRITE_TOOLS for c in last.tool_calls):   # defensive: an allowed read-only batch
        return Command(goto="tools")
    if state.get("retry_count"):                          # Stage 15: a retried answer may not start an action
        return Command(goto="agent", update={"messages": rejection_messages(
            last.tool_calls, "a re-checked answer may only read; the student did not ask for this action")})
    earlier = rejected_in_this_turn(state["messages"][:-1]) or state.get("rejected_reason")   # the planner path carries a step's rejection
    if earlier:
        print("approval: a further write call after a rejection in this turn; rejected without asking", file=sys.stderr)
        return Command(goto="agent", update={"messages": rejection_messages(
            last.tool_calls, f"an action was already rejected in this turn ({earlier}); the user is not asked again")})
    invalid = [(c, args_error(c["name"], c["args"])) for c in last.tool_calls]
    invalid = [(c, err) for c, err in invalid if err]
    if invalid:                                           # ToolNode would refuse it: the human is not asked to approve a call that cannot run
        print("approval: a call with invalid arguments; returned to the agent without asking", file=sys.stderr)
        problems = "; ".join(f"{c['name']}: {err}" for c, err in invalid)
        audit("args_invalid", "deny", guard="write_args", tools=sorted({c["name"] for c, _ in invalid}), detail=problems)   # Stage 14
        return Command(goto="agent", update={"messages": [
            ToolMessage(f"Not run: the batch held a call with invalid arguments ({problems}). Nothing was asked of the "
                        f"user and nothing was done; fix the arguments and call again.",
                        tool_call_id=c["id"], name=c["name"], status="error") for c in last.tool_calls]})
    request = approval_request(last)
    writes = sum(1 for c in request["tool_calls"] if c["name"] in WRITE_TOOLS)
    print(f"approval: {writes} action(s) awaiting a decision", file=sys.stderr)
    emit({"event": "approval_requested", "writes": writes, "actions": request.get("actions")})   # Stage 12: emitted
    decision = interrupt(request)                         # nothing with side effects above this line  (again on resume:
    decision = decision if isinstance(decision, dict) else {}                                   # the node re-runs)
    owner = state.get("user_id")
    if owner and current_user() != owner:                 # Stage 14: only the thread's owner decides its pending write;
        audit("resume_refused", "reject", guard="approval", thread_owner=owner)   # the turn ENDS here: it never goes on as
        return Command(goto=END, update={"safety_status": "blocked", "messages": rejection_messages(   # the other user
            last.tool_calls, "the decision came from a different user than the one who asked; nothing was run")
            + [guard_message(REFUSALS["owner"], "owner")]})
    action = decision.get("action")
    emit({"event": "approval_decided", "action": action if action in ("approve", "edit", "reject") else "invalid"})
    if action == "approve":
        return Command(goto="tools")
    if action == "edit":                                  # the user corrected the arguments
        calls = edited_calls(last.tool_calls, decision.get("tool_calls"))
        if calls:
            extra = {k: v for k, v in last.additional_kwargs.items() if k != "tool_calls"}   # the provider payload held the old args
            kept = {k["id"] for k in calls}
            dropped = [c["name"] for c in last.tool_calls if c["name"] in WRITE_TOOLS and c["id"] not in kept]
            if dropped:                                   # a write the user left out is this turn's decision (rejected_in_this_turn)
                extra["dropped_calls"] = dropped          # kept on the message, not sent to the provider
            edited = last.model_copy(update={"tool_calls": calls, "additional_kwargs": extra})   # same id: add_messages replaces the message
            return Command(goto="tools", update={"messages": [edited]})
        reason = "the edited actions were not valid, so nothing was run"
    elif action == "reject":
        reason = str(decision.get("reason") or "no reason given").strip()
    else:
        reason = f"unrecognised decision {decision!r}; nothing was run"
    return Command(goto="agent", update={"messages": rejection_messages(last.tool_calls, reason)})
