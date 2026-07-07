"""Phase 5 smoke test: same three branch-representative queries, through the same
compiled LangGraph state machine as Phase 4, but now printing the real entailment-
based citation verification (verified citations AND any flagged unsupported claims).

    venv\\Scripts\\python.exe -m graph.demo_phase5
"""

from graph.build import build_graph

QUERIES = [
    ("Correct", "What is the liability cap in the Falcon Well Services well intervention agreement?", "Falcon Well Services", 3),
    ("Incorrect", "Does the Vantage Energy Logistics transport agreement cover pandemics under force majeure?", "Vantage Energy Logistics LLC", 3),
    ("Ambiguous", "What is the liability cap in this agreement?", "Petrotech Equipment Co.", 2),
]


def initial_state(query: str, supplier: str, n_results: int) -> dict:
    return {
        "query": query,
        "filters": {"supplier": supplier} if supplier else None,
        "n_results": n_results,
        "retrieved_docs": [],
        "grades": [],
        "route": "",
        "corrected_docs": [],
        "rewritten_query": None,
        "glossary_hit": None,
        "answer": "",
        "citations": [],
        "unsupported_claims": [],
        "correction_path_taken": [],
    }


def main() -> None:
    graph = build_graph()
    for label, query, supplier, n_results in QUERIES:
        print(f"\n{'=' * 70}\nExpected branch: {label}\nQuery: {query}\n{'=' * 70}")
        final_state = graph.invoke(initial_state(query, supplier, n_results))

        print(f"\nRoute taken: {final_state['route']}")
        print("Node-by-node trace:")
        for step in final_state["correction_path_taken"]:
            print(f"  {step}")

        print(f"\nAnswer:\n{final_state['answer']}")
        print(f"\nVerified citations: {final_state['citations']}")
        if final_state["unsupported_claims"]:
            print("\nFLAGGED unsupported claims:")
            for item in final_state["unsupported_claims"]:
                print(f"  claim: {item['claim']!r}")
                print(f"  citation: [{item['citation']}]")
                print(f"  reason: {item['reason']}")
        else:
            print("\nNo unsupported claims flagged.")


if __name__ == "__main__":
    main()
