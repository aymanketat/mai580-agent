"""ONE state class. Add a field when a stage needs it. Never start a new class."""
from dataclasses import dataclass
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]   # Stage 1
    analysis: str      # Stage 2: what the student is really asking, and the facts needed
    draft: str         # Stage 2: first answer before review
    intent: str        # Stage 3: router label (paper_lookup, literature_search, citation, concept, other)
    profile: dict      # Stage 7: what the store knows about this student (loaded at the start of a run)
    user_id: str       # Stage 7: the owner of this thread (from the runtime context), so a thread is not resumed by another user
    retrieved_docs: list[dict]   # Stage 8: passages retrieved for the latest concept question (source, start, score, text); meaningful only between retrieve and grounded_answer, overwritten by the next retrieval


@dataclass
class Context:
    """Stage 7: runtime context, passed by the application at invoke time (context=Context(...)).
    The model never sees or chooses it; it decides whose memory the store reads and writes."""
    user_id: str            # set by your app after login, never by the model
