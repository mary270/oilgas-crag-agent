"""LangGraph node functions for the CRAG state machine.

Each node takes the current CragState and returns a partial update dict — LangGraph
merges it in (correction_path_taken uses an additive reducer, see graph/state.py, so
every node can append its own trace lines).

Deliberately thin: retrieve/grade/route/branch logic all reuse the exact functions
built and tested in Phase 3 (crag/grader.py, crag/corrective.py) rather than
reimplementing them here — this graph is an orchestration layer over that already-
verified logic, not a rewrite of it.
"""

import re
from typing import Literal

from crag.corrective import combine_ambiguous, corrective_requery, refine_correct
from crag.grader import RetrievalGrade, decide_route, grade_chunks
from crag.llm import get_synthesis_llm
from ingestion.store import get_collection


def _where_for(state) -> dict | None:
    supplier = state.get("supplier")
    return {"supplier": supplier} if supplier else None


def _query_collection(collection, query: str, where: dict | None, n_results: int) -> list[dict]:
    result = collection.query(query_texts=[query], n_results=n_results, where=where)
    return [
        {"id": id_, "document": doc, "metadata": meta}
        for id_, doc, meta in zip(result["ids"][0], result["documents"][0], result["metadatas"][0])
    ]


def retrieve(state: dict) -> dict:
    collection = get_collection()
    docs = _query_collection(collection, state["query"], _where_for(state), state.get("n_results", 3))
    return {
        "retrieved_docs": docs,
        "correction_path_taken": [f"[retrieve] {len(docs)} chunk(s) for query: {state['query']!r}"],
    }


def grade(state: dict) -> dict:
    docs = state["retrieved_docs"]
    if not docs:
        return {"grades": [], "correction_path_taken": ["[grade] no chunks retrieved, nothing to grade"]}
    graded = grade_chunks(state["query"], docs)
    grades = [{"chunk_id": chunk["id"], "relevance": g.relevance, "reason": g.reason} for chunk, g in graded]
    trace = [f"[grade] {g['chunk_id']} -> {g['relevance']} ({g['reason']})" for g in grades]
    return {"grades": grades, "correction_path_taken": trace}


def route_decision(state: dict) -> Literal["correct", "incorrect", "ambiguous"]:
    """Conditional-edge function, not a node: LangGraph calls this after `grade` to
    pick the next node. Reuses crag.grader.decide_route's majority-vote logic."""
    if not state["retrieved_docs"]:
        return "incorrect"
    grades = [RetrievalGrade(relevance=g["relevance"], reason=g["reason"]) for g in state["grades"]]
    return decide_route(grades)


def refine_correct_node(state: dict) -> dict:
    refined = refine_correct(state["retrieved_docs"])
    return {
        "route": "correct",
        "corrected_docs": refined,
        "correction_path_taken": [f"[correct] refined {len(refined)} chunk(s), no correction needed"],
    }


def corrective_incorrect_node(state: dict) -> dict:
    collection = get_collection()
    rewritten, requeried, glossary_hit = corrective_requery(state["query"], collection, _where_for(state))
    trace = [f"[incorrect] rewrote query to {rewritten!r}, re-retrieved {len(requeried)} chunk(s)"]
    if glossary_hit:
        trace.append("[incorrect] fell back to local glossary for a general definition")
    return {
        "route": "incorrect",
        "corrected_docs": requeried,
        "rewritten_query": rewritten,
        "glossary_hit": glossary_hit,
        "correction_path_taken": trace,
    }


def combine_ambiguous_node(state: dict) -> dict:
    collection = get_collection()
    refined = refine_correct(state["retrieved_docs"])
    rewritten, requeried, glossary_hit = corrective_requery(state["query"], collection, _where_for(state))
    combined = combine_ambiguous(refined, requeried)
    trace = [
        f"[ambiguous] combined {len(refined)} refined + {len(requeried)} corrective "
        f"chunk(s) = {len(combined)} total"
    ]
    if glossary_hit:
        trace.append("[ambiguous] fell back to local glossary for a general definition")
    return {
        "route": "ambiguous",
        "corrected_docs": combined,
        "rewritten_query": rewritten,
        "glossary_hit": glossary_hit,
        "correction_path_taken": trace,
    }


SYNTHESIS_SYSTEM_PROMPT = """You are a contract compliance assistant answering \
questions about oil & gas procurement contracts. You are given a user question and a \
set of retrieved contract clauses, each labeled with its source supplier and clause/ \
section id.

Write a concise, direct answer. Cite every factual claim inline in the form \
[Supplier Name, Section X]. If the retrieved clauses disagree, leave the answer \
incomplete, or defer to unattached material (a schedule, amendment, or blank amount \
that isn't in the text you were given), say so explicitly and surface every relevant \
figure rather than silently picking one. If a "general background" note is included \
below, you may use it only for definitional context, never as a stand-in for \
contract-specific facts, and must label it as general background, not from the \
contract."""


def synthesize(state: dict) -> dict:
    """Real Groq LLM call over the corrected_docs from whichever branch ran. Kept
    deliberately simple for Phase 4 — answer quality and inline-citation formatting
    get more scrutiny in Phase 5; this node exists so the graph produces a real,
    inspectable answer rather than a placeholder."""
    docs = state["corrected_docs"]
    context_lines = [
        f"[{chunk['metadata']['supplier']}, Section {chunk['metadata']['clause_id']} "
        f"- {chunk['metadata']['clause_heading']}]\n{chunk['document']}"
        for chunk in docs
    ]
    context = "\n\n".join(context_lines) if context_lines else "(no internal clauses retrieved)"
    if state.get("glossary_hit"):
        context += f"\n\n[General background, not contract-specific]\n{state['glossary_hit']}"

    prompt = f"Question: {state['query']}\n\nRetrieved clauses:\n{context}\n\nAnswer:"
    llm = get_synthesis_llm()
    response = llm.invoke([("system", SYNTHESIS_SYSTEM_PROMPT), ("human", prompt)])
    answer = response.content.strip()
    return {"answer": answer, "correction_path_taken": [f"[synthesize] drafted a {len(answer)}-char answer"]}


def verify_citations(state: dict) -> dict:
    """Lightweight Phase 4 placeholder: checks that every [Supplier, Section ...]
    citation in the answer actually corresponds to a retrieved chunk's clause id.
    Phase 5 replaces this with a real entailment check — does the cited chunk's
    text actually support the specific claim, not just does the citation exist."""
    answer = state.get("answer", "")
    cited = set(re.findall(r"\[([^\]]+)\]", answer))
    trace = []
    citations = []
    for citation in cited:
        matched = any(chunk["metadata"]["clause_id"] in citation for chunk in state["corrected_docs"])
        if matched:
            citations.append(citation)
        else:
            trace.append(f"[verify_citations] UNSUPPORTED citation not matched to a retrieved chunk: [{citation}]")
    if not trace:
        trace.append(f"[verify_citations] all {len(citations)} citation(s) matched a retrieved chunk")
    return {"citations": citations, "correction_path_taken": trace}
