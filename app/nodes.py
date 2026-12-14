"""Node functions. Each node returns an update (a dict), not the whole state."""
import os
import sys
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from app.llm import model
from app.state import Context, State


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
Intent = Literal["paper_lookup", "literature_search", "citation", "concept", "multi_step", "other"]   # multi_step: Stage 9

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
answer_general = _answer_node(
    ASSISTANT + "Answer briefly. If the request is outside papers and research, say what you can help with."
)


# ---------------------------------------------------------------- Stage 4
from app.tools import TOOLS  # noqa: E402  (tools import no model, so this stays cheap)

model_with_tools = model.bind_tools(TOOLS)


AGENT_PROMPT = SystemMessage(
    ASSISTANT + "Use the tools for every paper fact (authors, years, arXiv ids, abstracts) and for "
    "every citation; never answer those from memory. check_citation verifies a reference the student "
    "quotes; get_citation_count gives impact. search_abstracts finds papers by meaning when the student "
    "describes an idea rather than a title; cite its passages as [arxiv_id]. Find the arxiv_id first, "
    "then call the tools that need it. Copy citations verbatim. If a tool returns an error, say what "
    "could not be retrieved instead of guessing. When you have what you need, answer; do not repeat a "
    "call with the same arguments, and if two searches find nothing, say the collection has no such paper."
)


def agent(state: State) -> dict:
    # Stage 5: the same node now also sees the ToolMessages from earlier rounds and decides
    # whether to call more tools or to answer (the final_answer node is gone).
    prompt = SystemMessage(AGENT_PROMPT.content + profile_note(state))   # Stage 7
    return {"messages": [model_with_tools.invoke([prompt] + recent(state["messages"]))]}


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
    trimmed. `token_counter=len` counts messages, not tokens (Stage 12 measures real tokens)."""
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


def remember(state: State, runtime: Runtime[Context]) -> dict:
    """Last node of every run: update the profile with facts the student stated. Memory is
    best-effort: the extractor sees only the student's own recent messages (never tool output),
    its failures are logged and ignored, and the store is written only when something changed
    and the result is not empty."""
    user_id = _user_id(runtime)
    if not user_id or runtime.store is None:
        return {}
    namespace = (PROFILE_NAMESPACE, user_id)
    old = runtime.store.get(namespace, "profile")
    old_value = old.value if old else {}
    said = [m for m in recent(state["messages"]) if isinstance(m, HumanMessage)][-3:]
    if not said:
        return {}
    instructions = SystemMessage(
        f"Current profile of the student: {old_value}. Update it with any new facts the student "
        "stated about themselves in their messages below: their name, their thesis or project "
        "topic, papers they said they have read or are using, and preferences about answers. "
        "Keep existing facts unless the student corrected them; a correction replaces the old "
        "value. Do not add facts about other people, and do not add papers that were merely "
        "asked about. Return the full updated profile."
    )
    try:
        new = extractor.invoke([instructions] + said)
    except Exception as exc:                              # API error, refusal, validation: skip this turn
        print(f"[remember] profile not updated: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {}
    if new is None:
        return {}
    new_value = merge_profile(old_value, new.model_dump())
    if new_value != old_value and any(v not in (None, "", []) for v in new_value.values()):
        runtime.store.put(namespace, "profile", new_value)
    return {}


# ---------------------------------------------------------------- Stage 8
from app.rag import retrieve_docs  # noqa: E402  (no embedding call at import)

GROUNDED_RULES = (
    "Answer ONLY from the sources below, which are passages from papers in the collection. "
    "Cite every claim with the source id in square brackets exactly as shown, e.g. [2106.09685]. "
    "If the sources do not contain the answer, say that the collection does not cover it and "
    "do not answer from outside knowledge."
)


def _text(content) -> str:
    """Message content as plain text (content blocks are joined; anything else is dropped)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def retrieve(state: State) -> dict:
    """Workflow RAG, step 1: always retrieve for the student's latest message. The passages stay
    in the state only for grounded_answer; later turns overwrite them."""
    question = next((_text(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    return {"retrieved_docs": retrieve_docs(question) if question.strip() else []}


def grounded_answer(state: State) -> dict:
    """Workflow RAG, step 2: answer from the retrieved passages only, citing their ids."""
    docs = state.get("retrieved_docs") or []
    context = "\n\n".join(f"[{d['source']}] {d['text']}" for d in docs) or "(no sources retrieved)"
    # the grounding rule is the last instruction before the sources; the profile note comes first
    system = SystemMessage(ASSISTANT + profile_note(state) + "\n" + GROUNDED_RULES + "\n\nSOURCES:\n\n" + context)
    return {"messages": [model.invoke([system] + recent(state["messages"]))]}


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
    "asking for a paper's abstract or record; or several tasks in one message. A request that mixes "
    "an explanation with any lookup is complex. If unsure between simple and predictable choose "
    "predictable; between predictable and complex choose complex."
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


def classify_complexity(state: State, config=None) -> dict:
    """Stage 10 router node. One call returns the intent and the level; it reads the same recent()
    window as the Stage 3 classifier. A refused or failed call falls back to complex, the
    architecture with the most capability: a misroute upwards costs tokens, one downwards costs a
    wrong answer. `config` is injected by LangGraph (callbacks, so the call's tokens are counted);
    the function also works without it, as the tutorial's test calls it."""
    try:
        result = routing_classifier.invoke([SystemMessage(INTENT_GUIDE + "\n\n" + COMPLEXITY_GUIDE)] + recent(state["messages"]),
                                           config=config)
    except Exception as exc:                              # API error, refusal, validation
        print(f"[classify_complexity] fell back to complex: {type(exc).__name__}: {exc}", file=sys.stderr)
        result = None
    if result is None:
        return {"intent": UNCLASSIFIED, "complexity": "complex"}
    return {"intent": result.intent, "complexity": result.level}


def route_by_complexity(state: State) -> str:
    """Routing function, not a node: the level if it is one of the three, else complex (safest)."""
    level = state.get("complexity")
    return level if level in LEVELS else "complex"
