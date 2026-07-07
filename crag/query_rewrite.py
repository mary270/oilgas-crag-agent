"""Query rewriting for the CRAG 'incorrect' branch: reformulates a query that graded
as not addressing the question (e.g. expanding "liability cap" to "limitation of
liability, maximum liability, liability ceiling") before re-querying the corpus.

Uses the small/fast grader-tier model (crag.llm.get_grader_llm) rather than the
synthesis tier — reformulation is a simple task and doesn't need a 70B model.
"""

from crag.llm import get_grader_llm, groq_retry

REWRITE_SYSTEM_PROMPT = """You rewrite search queries for a contract-clause retrieval \
system. The original query failed to retrieve a relevant clause. Rewrite it to \
maximize the chance of matching the right clause by:
- expanding legal/insurance terminology to include common synonyms (e.g. "liability \
cap" -> "limitation of liability, maximum liability, liability ceiling"; "pandemic" \
-> "pandemic, epidemic, public health emergency, quarantine")
- keeping any supplier or contract name from the original query unchanged
- staying concise

Output ONLY the rewritten query text, nothing else — no preamble, no quotes."""


@groq_retry
def rewrite_query(original_query: str) -> str:
    llm = get_grader_llm()
    messages = [
        ("system", REWRITE_SYSTEM_PROMPT),
        ("human", original_query),
    ]
    result = llm.invoke(messages)
    return result.content.strip().strip('"')
