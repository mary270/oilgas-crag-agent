"""Compiles the CRAG LangGraph state machine:

    retrieve -> grade -> route (conditional edge)
        -> correct     -> refine_correct     -\
        -> incorrect   -> corrective_incorrect -+-> synthesize -> verify_citations -> END
        -> ambiguous   -> combine_ambiguous   -/
"""

from langgraph.graph import END, StateGraph

from graph.nodes import (
    combine_ambiguous_node,
    corrective_incorrect_node,
    grade,
    refine_correct_node,
    retrieve,
    route_decision,
    synthesize,
    verify_citations,
)
from graph.state import CragState


def build_graph():
    workflow = StateGraph(CragState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade", grade)
    workflow.add_node("refine_correct", refine_correct_node)
    workflow.add_node("corrective_incorrect", corrective_incorrect_node)
    workflow.add_node("combine_ambiguous", combine_ambiguous_node)
    workflow.add_node("synthesize", synthesize)
    workflow.add_node("verify_citations", verify_citations)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade",
        route_decision,
        {
            "correct": "refine_correct",
            "incorrect": "corrective_incorrect",
            "ambiguous": "combine_ambiguous",
        },
    )
    workflow.add_edge("refine_correct", "synthesize")
    workflow.add_edge("corrective_incorrect", "synthesize")
    workflow.add_edge("combine_ambiguous", "synthesize")
    workflow.add_edge("synthesize", "verify_citations")
    workflow.add_edge("verify_citations", END)

    return workflow.compile()
