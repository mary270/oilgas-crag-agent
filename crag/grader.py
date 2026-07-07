"""CRAG retrieval grader: an LLM-as-judge that scores each retrieved chunk as
correct/incorrect/ambiguous against the query, before generation ever happens."""

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from crag.llm import get_grader_llm, groq_retry

logger = logging.getLogger("crag.grader")


class RetrievalGrade(BaseModel):
    relevance: Literal["correct", "incorrect", "ambiguous"] = Field(
        description="Whether the retrieved clause directly and unambiguously answers the query"
    )
    reason: str = Field(description="One sentence justification for the grade")


GRADER_SYSTEM_PROMPT = """You are a retrieval quality grader for a contract-analysis \
system. Given a user question and one retrieved contract clause, grade whether the \
clause is relevant enough to answer the question.

- "correct": the clause directly and unambiguously answers the question with a
concrete, usable value or statement.
- "incorrect": the clause does not address the question's topic at all (wrong
subject, wrong supplier, or the topic the question asks about is simply never
mentioned anywhere in this clause).
- "ambiguous": the clause DOES address the question's topic by name, but does not
give a concrete, usable answer — e.g. it defers the amount to an attached
schedule/amendment that is missing or unfinished, leaves a blank ("$_______"), says
the term is "under negotiation" or "to be determined", or states two conflicting
figures. If the clause explicitly raises the topic but stops short of a firm answer,
that is "ambiguous", NOT "incorrect" — "incorrect" is reserved for clauses that never
raise the topic in the first place.

Example: question asks for a liability cap. A clause reading "the liability cap of
Supplier shall be as set forth in Schedule C, to be finalized upon a future Change
Order" IS on-topic (it names "liability cap") but gives no number — grade this
"ambiguous", not "incorrect".

Grade strictly against the clause text given — do not use outside knowledge of what a \
typical contract usually says."""


def _manual_json_grade(query: str, chunk_text: str, llm) -> RetrievalGrade:
    """Fallback path for models/setups where structured/tool-call output does not
    parse cleanly: a strict prompt + manual JSON parse with a retry loop."""
    prompt = (
        GRADER_SYSTEM_PROMPT
        + '\n\nRespond with ONLY a JSON object of the form '
        + '{"relevance": "correct|incorrect|ambiguous", "reason": "..."}\n\n'
        + f"Question: {query}\n\nRetrieved clause:\n{chunk_text}\n\nJSON:"
    )
    last_error: Exception | None = None
    for attempt in range(3):
        raw = llm.invoke(prompt).content
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            data = json.loads(raw[start:end])
            return RetrievalGrade(**data)
        except Exception as e:  # noqa: BLE001 - retry loop, log and try again
            last_error = e
            logger.warning("Grader JSON parse failed (attempt %d): %s", attempt + 1, e)
    raise RuntimeError(f"Grader failed to produce parseable JSON after retries: {last_error}")


@groq_retry
def grade_chunk(query: str, chunk_text: str) -> RetrievalGrade:
    llm = get_grader_llm()
    messages = [
        ("system", GRADER_SYSTEM_PROMPT),
        ("human", f"Question: {query}\n\nRetrieved clause:\n{chunk_text}"),
    ]
    try:
        structured_llm = llm.with_structured_output(RetrievalGrade)
        result = structured_llm.invoke(messages)
        return result if isinstance(result, RetrievalGrade) else RetrievalGrade(**result)
    except Exception as e:  # noqa: BLE001 - structured output unsupported/malformed
        logger.warning("Structured grader output failed, falling back to manual JSON parse: %s", e)
        return _manual_json_grade(query, chunk_text, llm)


def grade_chunks(query: str, chunks: list[dict]) -> list[tuple[dict, RetrievalGrade]]:
    """chunks: [{"id":..., "document":..., "metadata":...}, ...] as returned by the
    Chroma store. Grades each chunk independently against the query."""
    return [(chunk, grade_chunk(query, chunk["document"])) for chunk in chunks]


def decide_route(grades: list[RetrievalGrade]) -> Literal["correct", "incorrect", "ambiguous"]:
    """Majority vote across per-chunk grades, per the CRAG architecture: majority
    Correct -> refine; majority Incorrect -> corrective re-retrieval; no clear
    majority (including a plurality of Ambiguous, or a tie) -> combine both."""
    if not grades:
        return "incorrect"
    n = len(grades)
    correct = sum(1 for g in grades if g.relevance == "correct")
    incorrect = sum(1 for g in grades if g.relevance == "incorrect")
    if correct > n / 2:
        return "correct"
    if incorrect > n / 2:
        return "incorrect"
    return "ambiguous"
