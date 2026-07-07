"""Plain-function CRAG retrieval pipeline: retrieve -> grade -> route -> corrective
branch. This is the retrieval-correction logic itself; Phase 4 wires these same
steps into LangGraph nodes for the full agent state machine. Kept as callable
functions here so the correction logic can be tested independently of the graph.
"""

from dataclasses import dataclass, field
from typing import Literal

from crag.corrective import combine_ambiguous, corrective_requery, refine_correct
from crag.grader import decide_route, grade_chunks
from ingestion.store import get_collection


@dataclass
class RetrievalResult:
    query: str
    route: Literal["correct", "incorrect", "ambiguous"]
    final_chunks: list[dict]
    correction_path_taken: list[str] = field(default_factory=list)
    rewritten_query: str | None = None
    glossary_hit: str | None = None


def _query_collection(collection, query: str, where: dict | None, n_results: int) -> list[dict]:
    result = collection.query(query_texts=[query], n_results=n_results, where=where)
    return [
        {"id": id_, "document": doc, "metadata": meta}
        for id_, doc, meta in zip(result["ids"][0], result["documents"][0], result["metadatas"][0])
    ]


def run_crag_retrieval(query: str, supplier: str | None = None, n_results: int = 3) -> RetrievalResult:
    trace: list[str] = []
    where = {"supplier": supplier} if supplier else None

    collection = get_collection()
    retrieved = _query_collection(collection, query, where, n_results)
    trace.append(f"Retrieved {len(retrieved)} chunk(s) for query: {query!r}")

    if not retrieved:
        trace.append("No chunks retrieved at all - treating as Incorrect branch")
        rewritten, requeried, glossary_hit = corrective_requery(query, collection, where)
        trace.append(f"Rewrote query to {rewritten!r}, re-retrieved {len(requeried)} chunk(s)")
        if glossary_hit:
            trace.append("Fell back to local glossary for a general definition")
        return RetrievalResult(query, "incorrect", requeried, trace, rewritten, glossary_hit)

    graded = grade_chunks(query, retrieved)
    grades = [grade for _, grade in graded]
    for chunk, grade in graded:
        trace.append(
            f"  graded {chunk['metadata']['source_file']}::{chunk['metadata']['clause_id']} "
            f"as {grade.relevance} ({grade.reason})"
        )

    route = decide_route(grades)
    trace.append(f"Route decision: {route}")

    if route == "correct":
        final_chunks = refine_correct(retrieved)
        trace.append(f"Correct branch: refined {len(final_chunks)} chunk(s)")
        return RetrievalResult(query, route, final_chunks, trace)

    if route == "incorrect":
        rewritten, requeried, glossary_hit = corrective_requery(query, collection, where)
        trace.append(f"Incorrect branch: rewrote query to {rewritten!r}, re-retrieved {len(requeried)} chunk(s)")
        if glossary_hit:
            trace.append("Fell back to local glossary for a general definition")
        return RetrievalResult(query, route, requeried, trace, rewritten, glossary_hit)

    # ambiguous
    refined = refine_correct(retrieved)
    rewritten, requeried, glossary_hit = corrective_requery(query, collection, where)
    combined = combine_ambiguous(refined, requeried)
    trace.append(
        f"Ambiguous branch: combined {len(refined)} refined + {len(requeried)} "
        f"corrective chunk(s) = {len(combined)} total"
    )
    if glossary_hit:
        trace.append("Fell back to local glossary for a general definition")
    return RetrievalResult(query, route, combined, trace, rewritten, glossary_hit)
