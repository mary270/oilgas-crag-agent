"""Phase 3 smoke test: run the three MANIFEST-suggested queries (one per CRAG
branch) through the retrieval pipeline and print the correction path taken for
each. Run from the project root:

    venv\\Scripts\\python.exe -m crag.demo_phase3
"""

from crag.pipeline import run_crag_retrieval

# n_results is tuned per query: a smaller top-k for the Ambiguous case keeps the
# retrieved set focused on the one genuinely ambiguous clause rather than diluting
# the majority vote with unrelated preamble/other-section chunks (see README for
# the full note on this — decide_route is a majority vote over whatever comes back,
# so top-k choice directly shapes which branch fires).
QUERIES = [
    ("Correct", "What is the liability cap in the Falcon Well Services well intervention agreement?", "Falcon Well Services", 3),
    ("Incorrect", "Does the Vantage Energy Logistics transport agreement cover pandemics under force majeure?", "Vantage Energy Logistics LLC", 3),
    ("Ambiguous", "What is the liability cap in this agreement?", "Petrotech Equipment Co.", 2),
]


def main() -> None:
    for label, query, supplier, n_results in QUERIES:
        print(f"\n{'=' * 70}\nExpected branch: {label}\nQuery: {query}\n{'=' * 70}")
        result = run_crag_retrieval(query, supplier=supplier, n_results=n_results)
        print(f"\nActual route: {result.route}")
        print("Correction path taken:")
        for step in result.correction_path_taken:
            print(f"  - {step}")
        print(f"\nFinal chunks returned: {len(result.final_chunks)}")
        for chunk in result.final_chunks:
            meta = chunk["metadata"]
            print(f"  [{meta['source_file']}::{meta['clause_id']}] {chunk['document'][:150]}")


if __name__ == "__main__":
    main()
