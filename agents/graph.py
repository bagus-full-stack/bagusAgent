"""
agents/graph.py — Construction du StateGraph LangGraph.

Topologie :
  START
    → intent_router
        ├─ "chat"   → chat → END
        └─ "code"   → planner
                       → next_task
                       → coder
                       → executor
                       → reviewer
                       → router [conditionnel]
                           ├─ "retry"      → retry → coder
                           ├─ "next_task"  → next_task
                           └─ "finalize"   → finalize → END
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.nodes import (
    chat_node,
    coder_node,
    executor_node,
    finalize_node,
    intent_router_node,
    next_task_node,
    planner_node,
    retry_node,
    reviewer_node,
    router_node,
    subagent_dispatcher_node,
)
from core.state import AgentState


def build_graph(use_parallel: bool = False) -> CompiledStateGraph:
    """
    Construit et compile le graphe LangGraph.

    Args:
        use_parallel: Si True, utilise le dispatcher parallèle au lieu
                      du flux séquentiel coder → executor → reviewer.
    """
    builder = StateGraph(AgentState)

    # ── Nœuds ──────────────────────────────────────────────────────────────────
    builder.add_node("intent_router", intent_router_node)
    builder.add_node("chat", chat_node)
    builder.add_node("planner",    planner_node)
    builder.add_node("next_task",  next_task_node)
    builder.add_node("coder",      coder_node)
    builder.add_node("executor",   executor_node)
    builder.add_node("reviewer",   reviewer_node)
    builder.add_node("retry",      retry_node)
    builder.add_node("finalize",   finalize_node)

    if use_parallel:
        builder.add_node("subagent_dispatcher", subagent_dispatcher_node)

    # ── Point d'entrée ───────────────────────────────────────────────────────────
    builder.add_edge(START,"intent_router")

    # ── Routage selon l'intent ──────────────────────────────────────────────────
    builder.add_conditional_edges(
        "intent_router",
        lambda state: state.intent,
        {
            "chat": "chat",
            "code": "planner",
        },
    )

    # ── Chat termine directement ────────────────────────────────────────────────
    builder.add_edge("chat", END)

    # ── Flux code ──────────────────────────────────────────────────────────────
    builder.add_edge("planner",   "next_task")

    # Un échec déterministe (coder, gates, tests) saute le LLM et va droit au retry/finalize
    def after(ok_target: str):
        return lambda s: ok_target if not s.last_error else router_node(s)

    def guarded(src: str, ok_target: str) -> None:
        builder.add_conditional_edges(
            src, after(ok_target),
            {ok_target: ok_target, "retry": "retry", "finalize": "finalize"},
        )

    if use_parallel:
        builder.add_edge("next_task",  "subagent_dispatcher")
        guarded("subagent_dispatcher", "executor")
    else:
        builder.add_edge("next_task",  "coder")
        guarded("coder", "executor")

    guarded("executor", "reviewer")
    builder.add_edge("retry",     "coder")     # boucle d'auto-correction
    builder.add_edge("finalize",  END)

    # ── Arête conditionnelle (Router) ──────────────────────────────────────────
    builder.add_conditional_edges(
        "reviewer",
        router_node,
        {
            "retry":      "retry",
            "next_task":  "next_task",
            "finalize":   "finalize",
        },
    )

    # ── Compilation avec checkpointer ──────────────────────────────────────────
    graph = builder.compile(checkpointer=InMemorySaver())

    return graph


# Instance par défaut (mode séquentiel)
default_graph    = build_graph(use_parallel=False)
parallel_graph   = build_graph(use_parallel=True)
