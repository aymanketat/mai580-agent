"""ONE state class. Add a field when a stage needs it. Never start a new class."""
import operator
from dataclasses import dataclass
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# The step budget passed as recursion_limit to every run of the deployed graph (Stage 5; what it
# bounds today is explained next to AGENT_LIMIT in app/graph.py, which re-exports it). It lives here
# so app.monitor can read it without importing the model.
MAX_RETRIES = 2          # Stage 15: answers re-tried after a failed validation before the assistant abstains
# Stage 15: the deployed graph's longest path with reflection: __start__, input_guard, load_profile,
# classify_complexity, an architecture, validate, MAX_RETRIES x (add_critique, the architecture, validate),
# abstain, remember, output_guard = 9 + 3 x MAX_RETRIES = 15. Without reflection the graph needs 7. (It was 14 since
# Stage 7; 15 keeps every earlier budget test valid, see app/graph.py.)
RECURSION_LIMIT = 9 + 3 * MAX_RETRIES


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # Stage 1
    analysis: str      # Stage 2: what the student is really asking, and the facts needed
    draft: str         # Stage 2: first answer before review
    intent: str        # Stage 3: router label (paper_lookup, literature_search, citation, concept, other); Stage 9 adds multi_step; Stage 10 writes unclassified when the classifier call fails
    profile: dict      # Stage 7: what the store knows about this student (loaded at the start of a run)
    user_id: str       # Stage 7: the owner of this thread (from the runtime context), so a thread is not resumed by another user
    retrieved_docs: list[dict]   # Stage 8: passages retrieved for the latest concept question (source, start, score, text); meaningful only between retrieve and grounded_answer, overwritten by the next retrieval
    plan: list[str]    # Stage 9: the steps still to run; the planner writes it, the replanner replaces it (no reducer: the whole list is the update)
    past_steps: Annotated[list[tuple[str, str]], operator.add]   # Stage 9: (step, result) appended by every executor run
    complexity: str    # Stage 10: the complexity router's level (simple, predictable, complex); decides the architecture
    rejected_reason: str   # Stage 11 (planner path): an action the user rejected earlier in this request; the approval node refuses further writes without asking
    safety_status: str     # Stage 14: the guards' verdict for this request (ok, blocked, tool_denied, args_invalid, limit, redacted, leak_blocked); input_guard resets it every request
    safety_rule: str       # Stage 14: why input_guard blocked the request (owner, pattern:<name>, judge); read by refuse
    turn_calls: int        # Stage 14 (planner path): tool calls the request's earlier steps used, for the per-request limit
    turn_cost: float       # Stage 14 (planner path): the earlier steps' model cost in USD, for the per-request limit
    evaluation_score: float   # Stage 15: the validator's verdict on the latest answer (1.0 supported, 0.0 not)
    critique: list[str]       # Stage 15: the unsupported statements of the latest draft, built by code from verbatim quotes
    retry_count: int          # Stage 15: answers re-tried in this request; reset to 0 by load_profile on every request
    max_retries: int          # Stage 16: this request's retry budget, from the config (reflection.max_retries)


@dataclass
class Context:
    """Stage 7: runtime context, passed by the application at invoke time (context=Context(...)).
    The model never sees or chooses it; it decides whose memory the store reads and writes.
    Stage 14: it also decides whose library the tools touch and which tools the user may call (role)."""
    user_id: str            # set by your app after login, never by the model
    role: str = "student"   # Stage 14: "student" (all tools) or "guest" (read-only tools, no library); never from text
