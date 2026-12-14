"""build_graph(): all the wiring lives here. You write this file."""
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.memory import InMemoryStore

from app.nodes import (
    analyze, generate, review,
    classify, route_by_intent,
    answer_concept, answer_general,
    agent,
    load_profile, remember,
    retrieve, grounded_answer,
)
from app.planning import build_planner_graph, make_plan_execute   # Stage 9
from app.state import Context, State
from app.tools import TOOLS

# Stage 5: a loop needs a stop. A run of this graph costs 4 steps without any tool
# (load_profile, classify, agent, remember) plus 2 per agent -> tools round, and LangGraph stops
# a run whose step count reaches the limit, so 14 allows four tool rounds (12 steps). The
# installed default is 10007 (langgraph 1.2.12), not the 25 the docs mention, so without this an
# agent that keeps calling tools would make thousands of model calls.
RECURSION_LIMIT = 14
STEP_BUDGET_MESSAGE = "I could not finish this request within my step budget. Please ask a narrower question."


def repair_after_budget(graph, thread: dict):
    """Stage 6: when the step budget stops a run, the checkpoint keeps the partial turn, usually
    ending in an AI tool call whose results never arrived; the next question on that thread would
    then fail. Answer the dangling calls with the budget message and close the turn with the
    fallback reply, written as if the graph's last node had produced it, so the thread stays
    usable. A run that finished exactly at the limit needs no repair: its real answer is
    returned instead. Returns the message to show the user."""
    from langchain_core.messages import AIMessage, ToolMessage
    snapshot = graph.get_state(thread)
    messages = snapshot.values.get("messages") or []
    last = messages[-1] if messages else None
    if snapshot.next == () and last is not None and last.type == "ai" and not (getattr(last, "tool_calls", None) or []):
        return last                                       # finished: nothing dangling, answer present
    dangling = getattr(last, "tool_calls", None) or [] if last is not None else []
    repairs = [ToolMessage(STEP_BUDGET_MESSAGE, tool_call_id=c["id"]) for c in dangling]
    fallback = AIMessage(STEP_BUDGET_MESSAGE)
    final_node = "remember" if "remember" in graph.nodes else "agent"
    graph.update_state(thread, {"messages": repairs + [fallback]}, as_node=final_node)
    return fallback

# Stage 3 mapped every intent to its own answer node. Stage 4 sends the three intents that
# need paper data into one tool-using branch; Stage 8 grounds concept questions in the paper
# corpus (workflow RAG: retrieve, then answer from sources); other is still answered directly.
ROUTES = {
    "paper_lookup": "agent",
    "literature_search": "agent",
    "citation": "agent",
    "concept": "retrieve",
    "multi_step": "plan_execute",   # Stage 9: plan-then-execute for long requests
    "other": "answer_general",
}
RAG_MODES = {"workflow": "retrieve", "agentic": "agent", "none": "answer_concept"}   # where concept goes


def build_workflow():
    """Stage 2: the fixed path analyze -> generate -> review, kept as a graph of its own."""
    builder = StateGraph(State)
    builder.add_node("analyze", analyze)
    builder.add_node("generate", generate)
    builder.add_node("review", review)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "generate")
    builder.add_edge("generate", "review")
    builder.add_edge("review", END)
    return builder.compile()


def build_graph(checkpointer=None, store=None, rag: str = "workflow"):
    """Stage 6: the compiled graph saves its state after every step, keyed by the thread_id in
    the invoke config, so a thread remembers earlier turns.
    Stage 7: a store keeps a profile per user across threads; the user comes from the runtime
    context (invoke(..., context=Context(user_id=...))). Without a context the run is anonymous:
    no profile is read or written.
    Stage 8: concept questions are grounded in the paper corpus. rag="workflow" (default) routes
    them retrieve -> grounded_answer; "agentic" routes them to the agent, which has the
    search_abstracts tool; "none" answers them directly as before (the baseline).
    Stage 9: multi_step requests go to plan_execute, which runs the planner graph
    (planner -> executor -> replanner) on a fresh state and returns the final answer.

    checkpointer: None -> a fresh InMemorySaver (memory for this process only);
                  a saver such as SqliteSaver -> memory that survives a restart;
                  False -> no checkpointer at all (the Stage 5 behaviour, kept for experiments).
    store:        None -> a fresh InMemoryStore; a store such as SqliteStore -> profiles that
                  survive a restart.
    """
    if rag not in RAG_MODES:
        raise ValueError(f"rag must be one of {sorted(RAG_MODES)}, not {rag!r}")
    builder = StateGraph(State, context_schema=Context)
    builder.add_node("load_profile", load_profile)
    builder.add_node("classify", classify)
    builder.add_node("agent", agent)
    # handle_tool_errors=True turns any exception inside a tool into an error ToolMessage
    # instead of aborting the run (the default only does that for bad arguments).
    builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    builder.add_node("retrieve", retrieve)                 # Stage 8: workflow RAG (unreachable, not removed, in other modes)
    builder.add_node("grounded_answer", grounded_answer)
    builder.add_node("answer_concept", answer_concept)
    builder.add_node("answer_general", answer_general)
    builder.add_node("plan_execute", make_plan_execute(build_planner_graph()))   # Stage 9: a compiled graph inside a node
    builder.add_node("remember", remember)

    builder.add_edge(START, "load_profile")             # Stage 7: read the user's profile first
    builder.add_edge("load_profile", "classify")
    builder.add_conditional_edges("classify", route_by_intent, {**ROUTES, "concept": RAG_MODES[rag]})
    builder.add_edge("retrieve", "grounded_answer")
    builder.add_edge("grounded_answer", "remember")
    # The agent loop (ReAct): tools_condition -> "tools" while the last message has tool_calls,
    # else the final answer. Stage 5 closes the loop: after the tools run, control returns to
    # the agent, which looks at the results and decides whether to call more tools or to answer.
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "remember"})
    builder.add_edge("tools", "agent")      # Stage 4 had: "tools" -> "final_answer"
    builder.add_edge("answer_concept", "remember")       # Stage 7: every final answer passes
    builder.add_edge("answer_general", "remember")       # through remember before END
    builder.add_edge("plan_execute", "remember")         # Stage 9
    builder.add_edge("remember", END)
    store = store or InMemoryStore()
    if checkpointer is False:
        return builder.compile(store=store)
    return builder.compile(checkpointer=checkpointer or InMemorySaver(), store=store)


def build_rag_variant(kind: str):
    """Stage 8 experiment: the three ways to answer a question about the collection, as small
    graphs without router or memory (same questions; prompts and tools differ by design).
    "none": answer_concept alone; "workflow": retrieve -> grounded_answer;
    "agentic": the agent loop with its tools (including search_abstracts)."""
    builder = StateGraph(State)
    if kind == "none":
        builder.add_node("answer_concept", answer_concept)
        builder.add_edge(START, "answer_concept")
        builder.add_edge("answer_concept", END)
    elif kind == "workflow":
        builder.add_node("retrieve", retrieve)
        builder.add_node("grounded_answer", grounded_answer)
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "grounded_answer")
        builder.add_edge("grounded_answer", END)
    elif kind == "agentic":
        builder.add_node("agent", agent)
        builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
    else:
        raise ValueError(f"unknown RAG variant {kind!r}")
    return builder.compile()
