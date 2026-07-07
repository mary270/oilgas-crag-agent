"""Citation verification for synthesized answers: a real entailment check, not just
"does this citation point at a real chunk" (that structural-only check was Phase 4's
placeholder in graph/nodes.py). For each claim/citation pair in the answer, this
confirms the cited chunk's text actually supports what is being claimed — using the
same small/fast Groq tier as the retrieval grader, since this is a lightweight
yes/no classification per the brief, not full RAGAS.
"""

import re

from pydantic import BaseModel, Field

from crag.llm import get_grader_llm, groq_retry, invoke_structured


class EntailmentCheck(BaseModel):
    supported: bool = Field(
        description="Whether the clause text actually supports the specific claim next to it"
    )
    reason: str = Field(description="One sentence justification")


ENTAILMENT_SYSTEM_PROMPT = """You check whether a specific claim from a generated \
answer is actually supported by the contract clause text it was cited against.

Grade "supported": true only if the clause text contains information that directly \
backs up the claim (the same figure, the same statement, or a clear paraphrase).
Grade "supported": false if the clause is silent on the claim, contradicts it, or \
only partially supports it.

Judge only the clause text given — do not use outside knowledge of what a typical \
contract usually says."""


@groq_retry
def check_entailment(claim: str, chunk_text: str) -> EntailmentCheck:
    llm = get_grader_llm()
    user_prompt = f"Claim: {claim}\n\nCited clause text:\n{chunk_text}"
    return invoke_structured(llm, EntailmentCheck, ENTAILMENT_SYSTEM_PROMPT, user_prompt)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def extract_claim_citation_pairs(answer: str) -> list[tuple[str, str]]:
    """Pairs each [citation] with the claim it supports. Only the LAST sentence of
    the text since the previous citation is used as the claim (not the whole
    block), so a citation trailing a multi-sentence run only gets checked against
    the one sentence it actually follows — otherwise an unrelated earlier sentence
    in the same block gets wrongly bundled into this citation's claim and can make
    a perfectly supported citation look unsupported. This is a simple heuristic
    (not a real sentence tokenizer) and assumes the synthesis prompt's instruction
    to place each citation at the end of the sentence it supports; it can still
    misfire on citations placed mid-sentence."""
    pattern = re.compile(r"\[([^\]]+)\]")
    pairs = []
    last_end = 0
    for match in pattern.finditer(answer):
        block = answer[last_end : match.start()].strip(" .")
        citation = match.group(1)
        if block:
            sentences = [s for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
            claim = sentences[-1].strip(" .") if sentences else block
            if claim:
                pairs.append((claim, citation))
        last_end = match.end()
    return pairs


def _find_matching_chunk(citation: str, chunks: list[dict]) -> dict | None:
    for chunk in chunks:
        meta = chunk["metadata"]
        if meta["clause_id"] in citation and meta["supplier"] in citation:
            return chunk
    return None


def verify_answer_citations(answer: str, corrected_docs: list[dict]) -> dict:
    """Returns {"verified_citations": [...], "unsupported_claims": [...], "trace": [...]}.

    unsupported_claims entries are {"citation", "claim", "reason"} — covering both
    failure modes: a citation that doesn't match any retrieved chunk at all, and a
    citation that matches a chunk whose text doesn't actually support the claim.
    """
    pairs = extract_claim_citation_pairs(answer)
    verified: list[str] = []
    unsupported: list[dict] = []
    trace: list[str] = []

    for claim, citation in pairs:
        chunk = _find_matching_chunk(citation, corrected_docs)
        if chunk is None:
            unsupported.append(
                {"citation": citation, "claim": claim, "reason": "citation does not match any retrieved chunk"}
            )
            trace.append(f"[verify_citations] UNSUPPORTED (no matching chunk): [{citation}]")
            continue

        check = check_entailment(claim, chunk["document"])
        if check.supported:
            verified.append(citation)
            trace.append(f"[verify_citations] verified [{citation}]: {check.reason}")
        else:
            unsupported.append({"citation": citation, "claim": claim, "reason": check.reason})
            trace.append(f"[verify_citations] UNSUPPORTED (entailment failed) [{citation}]: {check.reason}")

    if not pairs:
        trace.append("[verify_citations] no bracket citations found in the answer")

    # dedupe while preserving order: a citation can legitimately back more than one
    # claim in the answer, but should only be listed once as verified. Note it can
    # still also appear in unsupported_claims if a DIFFERENT claim attached to the
    # same citation failed entailment — that is not a contradiction, it means some
    # of the claims next to that citation checked out and at least one did not.
    seen: set[str] = set()
    deduped_verified = [c for c in verified if not (c in seen or seen.add(c))]

    return {"verified_citations": deduped_verified, "unsupported_claims": unsupported, "trace": trace}
