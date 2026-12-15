"""build_graph(): all the wiring lives here. You write this file.

Stage 10: every architecture is a compiled subgraph over the one State (build_direct_graph,
build_rag_graph, build_agent_graph, build_planner_graph; build_workflow is the Stage 2 path, kept
as a builder but not on the route). A complexity router (classify_complexity) sends each request to
the cheapest architecture that solves it; the choice is measured in the Stage 10 experiment.
"""
import json
from typing import Annotated
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.store.memory import InMemoryStore
from typing_extensions import TypedDict

from app.monitor import emit                           # Stage 12
from app.nodes import (
    analyze, generate, review,
    classify_complexity, route_by_complexity,
    answer_concept, answer_general,
    agent,
    load_profile, remember,
    retrieve, grounded_answer,
    recent, _drop_unanswered_tool_calls, _text,
    changed_texts, make_agent, make_answer_general, make_classify_complexity, make_grounded_answer, make_retrieve,   # Stage 16
)
from app import config as agent_config                  # Stage 16: the versioned configuration
from app.guards import register_prompts                 # Stage 16: a config's prompts join the leak check
from app.planning import build_planner_graph, build_react_graph, make_plan_execute   # Stage 9
from app.guards import input_guard, output_guard, refuse, route_after_input            # Stage 14
from app.reflection import (VALIDATED, abstain, add_critique, reflection_enabled,        # Stage 15
                            reset_per_request, route_after_validate, validate)
from app.state import RECURSION_LIMIT, Context, State   # RECURSION_LIMIT is defined in app/state.py

# Budgets (langgraph 1.2.12, measured with stubs in tests/test_stage09.py and tests/test_stage10.py: a
# run finishes iff its node executions including __start__ are at most the limit).
# Stage 10 changed what RECURSION_LIMIT bounds. The deployed graph itself executes at most five nodes
# (__start__, load_profile, classify_complexity, one architecture, remember). A compiled subgraph used
# directly as a node (direct_answer, workflow) runs under the same limit with its OWN counter (2 and 3
# executions). The loops do not ride on this limit at all: the agent loop runs inside make_run_agent
# with AGENT_LIMIT and the planner inside make_plan_execute with PLANNER_LIMIT, so raising
# RECURSION_LIMIT no longer changes how many tool rounds the agent gets (in Stages 7-9 it did: the
# memory nodes shared the loop's counter and 14 meant four rounds). 14 is kept for the scripts that
# pass it. The installed default is 10007, not the 25 the docs mention.
AGENT_ROUNDS = 5
AGENT_LIMIT = 2 + 2 * AGENT_ROUNDS      # 12: __start__ + agent + 5 x (tools, agent): the Stage 5 / Stage 9 loop budget
# Five rounds the agent can act on. A run that overruns has executed six agent calls and six tool
# rounds when the limit trips (the sixth round's tool results arrive before the error, measured in
# tests/test_stage10.py), so a budget-stopped run costs six calls and its sixth round's results reach
# only the budget message, never the model.
# Stage 11: the limit bounds each SEGMENT between pauses, not the turn. A run resumed after an
# approval decision counts its steps from the resumed checkpoint (langgraph 1.2.12 pregel loop:
# stop = resumed step + recursion_limit), so one approved write round lets the loop run up to five
# more rounds (measured: tests/test_stage11.py). Every extension needs a human decision, so a turn
# is bounded by (approvals + 1) x AGENT_ROUNDS; this is accepted and documented, not corrected.
# RECURSION_LIMIT (15 since Stage 15, derived from the reflection path) is defined in app/state.py (imported
# above); AGENT_LIMIT and PLANNER_LIMIT are the loops' own budgets.
STEP_BUDGET_MESSAGE = "I could not finish this request within my step budget. Please ask a narrower question."


def repair_after_budget(graph, thread: dict):
    """Stage 6: when the step budget stops a run, the checkpoint keeps the partial turn, usually
    ending in an AI tool call whose results never arrived; the next question on that thread would
    then fail. Answer the dangling calls with the budget message and close the turn with the
    fallback reply, written as if the graph's last node had produced it, so the thread stays
    usable. A run that finished exactly at the limit needs no repair: its real answer is
    returned instead. Returns the message to show the user. Since Stage 10 the agent loop
    catches its own budget error (make_run_agent), so this is reached only if the parent graph
    itself is stopped."""
    snapshot = graph.get_state(thread)
    messages = snapshot.values.get("messages") or []
    last = messages[-1] if messages else None
    if snapshot.next == () and last is not None and last.type == "ai" and not (getattr(last, "tool_calls", None) or []):
        return last                                       # finished: nothing dangling, answer present
    dangling = getattr(last, "tool_calls", None) or [] if last is not None else []
    repairs = [ToolMessage(STEP_BUDGET_MESSAGE, tool_call_id=c["id"]) for c in dangling]
    fallback = AIMessage(STEP_BUDGET_MESSAGE)
    final_node = next((n for n in ("output_guard", "remember", "agent") if n in graph.nodes), "agent")   # Stage 14: the graph's last node
    graph.update_state(thread, {"messages": repairs + [fallback]}, as_node=final_node)
    return fallback


def pending_approval(graph, thread: dict) -> dict | None:
    """Stage 11: the approval request waiting on this thread (the interrupt payload: question,
    actions, tool_calls), or None. Check it before resuming: Command(resume=...) sent to a thread
    with nothing pending starts a new run from the beginning (measured in tests/test_stage11.py),
    and a new question sent while a request is pending abandons it and asks again."""
    snapshot = graph.get_state(thread, subgraphs=True)
    if snapshot.interrupts:                               # the parent-level view of the pause
        return _leaf_interrupt(snapshot)
    return None


def _leaf_interrupt(snapshot):
    """The payload of the pause as the innermost (leaf) task sees it: a stale parent-level interrupt
    whose inner task no longer waits (the loop finished after a crash) must not be re-asked."""
    for task in snapshot.tasks:
        inner = getattr(task, "state", None)
        if inner is not None and hasattr(inner, "tasks"):   # a nested snapshot: look inside
            found = _leaf_interrupt(inner)
            if found is not None:
                return found
            continue
        for intr in task.interrupts:
            return intr.value
    return None


# ---------------------------------------------------------------- the architectures (Stage 10 builders)
class DirectOutput(TypedDict, total=False):
    """Stage 10: what a subgraph used as a node writes back to the parent. A compiled subgraph used
    directly as a node returns its WHOLE state as the parent's update, so a channel with an additive
    reducer (past_steps, operator.add) would be appended to itself on every pass (measured in
    tests/test_stage10.py). With an output schema only the listed channels come back: messages
    (deduplicated by id) for the direct subgraph, plus retrieved_docs for the RAG one, as that
    subgraph last saw it."""
    messages: Annotated[list, add_messages]


class RagOutput(DirectOutput, total=False):
    retrieved_docs: list


def build_direct_graph(node=answer_general):
    """Stage 1/3 architecture: one model call. The node is the Stage 3 'other' answer node (persona
    prompt + profile note), so the direct version of the experiment is exactly the hybrid's simple
    branch. START -> direct_answer -> END."""
    builder = StateGraph(State, output_schema=DirectOutput)
    builder.add_node("direct_answer", node)
    builder.add_edge(START, "direct_answer")
    builder.add_edge("direct_answer", END)
    return builder.compile(checkpointer=False)


def build_workflow():
    """Stage 2: the fixed path analyze -> generate -> review, kept as a builder (tests/test_stage02.py).
    Not on any route: Stage 2's own experiment scored it below one model call (3.4 vs 3.9) at 27x the
    input tokens."""
    builder = StateGraph(State)
    builder.add_node("analyze", analyze)
    builder.add_node("generate", generate)
    builder.add_node("review", review)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", "generate")
    builder.add_edge("generate", "review")
    builder.add_edge("review", END)
    return builder.compile()


def build_rag_graph(cfg=None):
    """Stage 8 workflow RAG: retrieve -> grounded_answer (one embedding, one model call); the
    'predictable' architecture. Stage 16: the nodes of a config (default: the module's, i.e. v001)."""
    builder = StateGraph(State, output_schema=RagOutput)
    builder.add_node("retrieve", make_retrieve(cfg) if cfg is not None else retrieve)
    builder.add_node("grounded_answer", make_grounded_answer(cfg) if cfg is not None else grounded_answer)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grounded_answer")
    builder.add_edge("grounded_answer", END)
    return builder.compile(checkpointer=False)


def build_agent_graph(node=agent):
    """Stage 5 ReAct loop agent <-> tools with the six tools (app.planning.build_react_graph is the
    single definition; the Stage 9 executor uses it with step_agent)."""
    return build_react_graph(node)


def _tool_result_is_error(m) -> bool:
    """A tool result that reports a failure. ToolNode marks raised exceptions status='error'; the
    project's tools return their failures as {"error": ...} with status 'success' (Stage 5: a
    rate-limited count, an unknown id), and the budget note must not present those as something
    the tools found (app.planning.successful_tools applies the same rule to provenance)."""
    if getattr(m, "status", "success") == "error":
        return True
    text = _text(m.content).strip()
    if not text:
        return True
    try:
        payload = json.loads(text)
    except ValueError:
        return False
    return isinstance(payload, dict) and "error" in payload


def make_run_agent(agent_graph, limit: int = AGENT_LIMIT):
    """The main-graph node for the agent loop. It runs the compiled loop with its own budget on the
    recent window and returns the NEW messages (tool calls, tool results, answer), so the thread keeps
    the trace as in Stages 5-9. Measured (tests/test_stage10.py): a compiled loop added directly as a
    node runs under the parent's recursion_limit with its own counter (six rounds under 14) and its
    GraphRecursionError aborts the run before remember; the wrapper decouples the budget from the
    parent and turns the error into the budget message plus what the tools had found, so remember
    always runs and the thread never holds an unanswered tool call."""
    def run_agent(state: State, config=None) -> dict:
        window = recent(state["messages"])
        inputs = {"messages": window, "profile": state.get("profile") or {},
                  "user_id": state.get("user_id"), "safety_status": "ok"}   # Stage 14: the owner (approval check) and a fresh verdict
        if state.get("retry_count"):                      # Stage 15: a retried answer sees the critique in its prompt
            inputs.update(retry_count=state["retry_count"], critique=state.get("critique") or [])
            # the rejected drafts are hidden from the window, but their model calls still count towards the limit
            from app.guards import GUARD_FLAG, turn_usage
            msgs = state["messages"]
            start = max((i for i, m in enumerate(msgs) if m.type == "human"), default=-1)
            hidden = [m for m in msgs[start + 1:] if (getattr(m, "additional_kwargs", None) or {}).get(GUARD_FLAG) == "reflection_rejected"]
            inputs["turn_cost"] = turn_usage(hidden)[1]
        seen = {m.id for m in state["messages"] if m.id}  # through add_messages every parent message carries an id

        def fresh(messages):                              # the loop's messages the parent does not hold yet
            if len(seen) == len(state["messages"]):
                return [m for m in messages if m.id not in seen]
            return messages[len(window):]                 # id-less messages (a node called directly): the old slice
        last = inputs
        try:
            # Stage 11: the parent's config (thread, checkpoint namespace, callbacks) is passed down, so a
            # pause at the loop's approval node is saved under this thread and resumes from the loop's own
            # checkpoint when this node runs again with Command(resume=...).
            for last in agent_graph.stream(inputs, {**(config or {}), "recursion_limit": limit}, stream_mode="values"):
                pass                                      # keep the latest state: it survives a budget error
            # the NEW messages are those the parent does not hold yet, by id: a resumed run may recompute a
            # different window (MAX_HISTORY_MESSAGES changed between the pause and the resume), so a slice
            # by the window's length would drop the trace or the answer
            out = {"messages": fresh(last["messages"])}
            if last.get("safety_status") not in (None, "ok"):   # Stage 14: a denial or a limit inside the loop is on record
                out["safety_status"] = last["safety_status"]
            return out
        except GraphRecursionError:                       # the loop's own budget ran out
            new = fresh(last["messages"])
            found = [f"{m.name}: {_text(m.content)[:200]}" for m in new
                     if isinstance(m, ToolMessage) and not _tool_result_is_error(m)]
            emit({"event": "budget_exhausted", "node": "agent", "limit": limit,                 # Stage 12
                  "tool_results": len([m for m in new if isinstance(m, ToolMessage)]), "usable": len(found)})
            note = STEP_BUDGET_MESSAGE
            if found:
                note += " What the tools found before the budget ran out: " + "; ".join(found)
            return {"messages": _drop_unanswered_tool_calls(new) + [AIMessage(note)]}
    return run_agent


# ---------------------------------------------------------------- the hybrid (Stage 10 wiring)
SUBGRAPH_FOR_LEVEL = {"simple": "direct_answer", "predictable": "workflow", "complex": "agent"}
COMPLEX_ROUTES = {"agent": "agent", "planner": "plan_execute"}   # Stage 9's data keeps the planner off the default path


def _architecture(route: str, cfg=None):
    """The node the hybrid and the single-architecture versions share for each route. Stage 16: built from a config
    when one is given (the planner route keeps its own prompts)."""
    if route == "direct_answer":
        return build_direct_graph(make_answer_general(cfg)) if cfg is not None else build_direct_graph()
    if route == "workflow":
        return build_rag_graph(cfg)                        # compiled graph used as a node
    if route == "agent":
        return make_run_agent(build_agent_graph(make_agent(cfg)) if cfg is not None else build_agent_graph())   # own budget
    if route == "plan_execute":
        return make_plan_execute(build_planner_graph())    # wrapped: fresh state, past_steps never shared
    raise ValueError(f"unknown architecture {route!r}")


def build_hybrid(memory: bool, complex_route: str = "agent", checkpointer=None, store=None, reflection: bool = False,
                 cfg=None):
    """classify_complexity -(route_by_complexity)-> {direct_answer | workflow | agent or plan_execute}.
    memory=True adds load_profile before and remember after (the deployed graph); memory=False is the
    experiment's hybrid version, so a single-architecture version differs from it by exactly the
    classifier node."""
    if complex_route not in COMPLEX_ROUTES:
        raise ValueError(f"complex_route must be one of {sorted(COMPLEX_ROUTES)}, not {complex_route!r}")
    routes = {**SUBGRAPH_FOR_LEVEL, "complex": COMPLEX_ROUTES[complex_route]}
    builder = StateGraph(State, context_schema=Context)
    builder.add_node("classify_complexity", make_classify_complexity(cfg) if cfg is not None else classify_complexity)
    for node in sorted(set(routes.values())):
        builder.add_node(node, _architecture(node, cfg))
    builder.add_conditional_edges("classify_complexity", route_by_complexity, routes)
    if memory:
        # Stage 14: input_guard first (a blocked request is refused and ends there), output_guard last
        builder.add_node("input_guard", input_guard)
        builder.add_node("refuse", refuse)
        # Stage 7: read the user's profile first; Stage 15: and start the request with no retries
        builder.add_node("load_profile", reset_per_request(load_profile, (cfg or agent_config.V001).reflection.max_retries)
                         if reflection else load_profile)
        builder.add_node("remember", remember)
        builder.add_node("output_guard", output_guard)
        builder.add_edge(START, "input_guard")
        builder.add_conditional_edges("input_guard", route_after_input, {"refuse": "refuse", "load_profile": "load_profile"})
        builder.add_edge("refuse", END)
        builder.add_edge("load_profile", "classify_complexity")
        validated = {n for n in set(routes.values()) if reflection and n in VALIDATED}
        for node in set(routes.values()) - validated:
            builder.add_edge(node, "remember")               # every final answer passes through remember
        if validated:                                        # Stage 15: the RAG and agent answers are checked first
            builder.add_node("validate", validate)
            builder.add_node("add_critique", add_critique)
            builder.add_node("abstain", abstain)
            for node in validated:
                builder.add_edge(node, "validate")
            builder.add_conditional_edges("validate", route_after_validate,
                                          {"respond": "remember", "add_critique": "add_critique", "abstain": "abstain"})
            builder.add_conditional_edges("add_critique", route_by_complexity,   # back to the same architecture
                                          {lvl: n for lvl, n in routes.items() if n in validated})
            builder.add_edge("abstain", "remember")
        builder.add_edge("remember", "output_guard")
        builder.add_edge("output_guard", END)
    else:
        builder.add_edge(START, "classify_complexity")
        for node in set(routes.values()):
            builder.add_edge(node, END)
        return builder.compile()
    store = store or InMemoryStore()
    if checkpointer is False:
        return builder.compile(store=store)
    return builder.compile(checkpointer=checkpointer or InMemorySaver(), store=store)


def build_graph(checkpointer=None, store=None, complex_route: str = "agent", reflection: bool | None = None, config=None,
                config_sha: str | None = None, config_path: str | None = None):
    """The deployed graph: load_profile -> classify_complexity -> one architecture -> remember.
    Stage 6: the compiled graph saves its state after every step, keyed by the thread_id in the
    invoke config, so a thread remembers earlier turns.
    Stage 7: a store keeps a profile per user across threads; the user comes from the runtime
    context (invoke(..., context=Context(user_id=...))). Without a context the run is anonymous.
    Stage 10: the Stage 3 intent router is replaced by the complexity router; simple -> direct_answer
    (one model call), predictable -> workflow (Stage 8 RAG), complex -> agent (Stage 5 loop) by
    default, or the Stage 9 planner with complex_route="planner".

    checkpointer: None -> a fresh InMemorySaver (memory for this process only);
                  a saver such as SqliteSaver -> memory that survives a restart;
                  False -> no checkpointer at all (kept for experiments).
    store:        None -> a fresh InMemoryStore; a store such as SqliteStore -> profiles that
                  survive a restart.
    """
    if reflection is None:                                # Stage 15: REFLECTION=0 builds the Stage 14 graph
        reflection = reflection_enabled()
    # Stage 16: the configuration (an AgentConfig passed in, else AGENT_CONFIG, else config/v001.json)
    if config is None:
        config, sha, path = agent_config.from_env()
    else:                                                  # run.py passes the deployed version's sha and path
        sha = config_sha or agent_config.canonical_sha(config.model_dump(exclude_none=True))
        path = config_path
    agent_config.LAST_BUILT.update(version=config.version, sha=sha, path=path)
    register_prompts(changed_texts(config))              # a candidate's changed text joins the output guard's leak check
    return build_hybrid(memory=True, complex_route=complex_route, checkpointer=checkpointer, store=store,
                        reflection=reflection, cfg=config)


def build_fixed(route: str):
    """One architecture alone: a one-node parent around the same node the hybrid uses for that
    route, so the single-architecture versions of the experiment differ from the hybrid by exactly
    classify_complexity (same budgets, same streaming, same token accounting)."""
    builder = StateGraph(State, context_schema=Context)
    builder.add_node(route, _architecture(route))
    builder.add_edge(START, route)
    builder.add_edge(route, END)
    return builder.compile()


VERSIONS = {"direct": "direct_answer", "workflow": "workflow", "agent": "agent", "planner": "plan_execute"}


def build_version(name: str):
    """The Stage 10 experiment's systems: direct, workflow, agent, planner (one architecture each,
    no memory nodes) and hybrid (classifier + the three default architectures, no memory nodes).
    Stage 11: these versions have no checkpointer, so a write tool's approval pause cannot be resumed: the run ends with
    '__interrupt__' in the result, no answer and nothing written (tests/test_stage11.py). The Stage 10 request
    sets contain no action requests."""
    if name == "hybrid":
        return build_hybrid(memory=False)
    if name in VERSIONS:
        return build_fixed(VERSIONS[name])
    raise ValueError(f"unknown version {name!r}; choose one of {sorted(VERSIONS) + ['hybrid']}")


def build_rag_variant(kind: str):
    """Stage 8 experiment: the three ways to answer a question about the collection, as small
    graphs without router or memory. "none": answer_concept alone; "workflow": retrieve ->
    grounded_answer; "agentic": the agent loop with its tools (including search_abstracts)."""
    if kind == "none":
        builder = StateGraph(State)
        builder.add_node("answer_concept", answer_concept)
        builder.add_edge(START, "answer_concept")
        builder.add_edge("answer_concept", END)
        return builder.compile()
    if kind == "workflow":
        return build_rag_graph()
    if kind == "agentic":
        return build_agent_graph()
    raise ValueError(f"unknown RAG variant {kind!r}")
