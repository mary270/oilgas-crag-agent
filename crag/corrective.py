"""The three CRAG corrective branches, applied after grading a retrieved set:

- Correct (majority): refine_correct() strips noise, keeps the chunks as-is.
- Incorrect (majority): corrective_requery() rewrites the query, re-queries the
  internal corpus, and only falls back to the local glossary for a general
  definition if re-retrieval still comes up empty.
- Ambiguous: combine_ambiguous() merges the refined internal chunks with a
  corrective re-retrieval pass.
"""

import re

from crag.query_rewrite import rewrite_query
from crag.websearch import lookup_general_definition


def refine_correct(chunks: list[dict]) -> list[dict]:
    """Correct branch: strip whitespace noise, keep clause text as-is. Clauses are
    already clause-sized (see ingestion/chunker.py), so there is little noise beyond
    normalizing whitespace left by the raw contract text."""
    refined = []
    for chunk in chunks:
        text = re.sub(r"[ \t]+", " ", chunk["document"]).strip()
        refined.append({**chunk, "document": text})
    return refined


def corrective_requery(
    original_query: str, collection, where: dict | None, n_results: int = 5
) -> tuple[str, list[dict], str | None]:
    """Incorrect branch: rewrite the query and re-query the internal corpus. Only
    falls back to the local glossary (general definitions ONLY) if the rewritten
    re-query still returns nothing — the glossary must never stand in for actual
    contract content."""
    rewritten = rewrite_query(original_query)
    result = collection.query(query_texts=[rewritten], n_results=n_results, where=where)
    requeried_chunks = [
        {"id": id_, "document": doc, "metadata": meta}
        for id_, doc, meta in zip(result["ids"][0], result["documents"][0], result["metadatas"][0])
    ]
    glossary_hit = lookup_general_definition(original_query) if not requeried_chunks else None
    return rewritten, requeried_chunks, glossary_hit


def combine_ambiguous(refined_chunks: list[dict], corrective_chunks: list[dict]) -> list[dict]:
    """Ambiguous branch: merge refined internal chunks with a corrective re-retrieval
    pass, deduping by chunk id (a chunk can legitimately show up in both passes)."""
    seen: set[str] = set()
    combined = []
    for chunk in [*refined_chunks, *corrective_chunks]:
        if chunk["id"] in seen:
            continue
        seen.add(chunk["id"])
        combined.append(chunk)
    return combined
