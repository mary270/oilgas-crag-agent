"""LangGraph state schema for the CRAG pipeline.

correction_path_taken uses an additive reducer (operator.add) so every node can
append its own trace lines without clobbering the ones written by earlier nodes —
this is what makes the correction visibly show up as a running log instead of a
black box, per the brief's Phase 4 goal.
"""

import operator
from typing import Annotated, Literal, TypedDict


class CragState(TypedDict):
    query: str
    filters: dict[str, str] | None  # e.g. {"supplier": "...", "contract_type": "..."}
    n_results: int

    retrieved_docs: list[dict]
    grades: list[dict]
    route: Literal["correct", "incorrect", "ambiguous", ""]

    corrected_docs: list[dict]
    rewritten_query: str | None
    glossary_hit: str | None

    answer: str
    citations: list[str]
    unsupported_claims: list[dict]

    correction_path_taken: Annotated[list[str], operator.add]
