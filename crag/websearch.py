"""Narrow 'web search' fallback: GENERAL contract/insurance clause term definitions
ONLY. This must never be used to answer questions about specific contract content
(numbers, suppliers, dates, which clause a given contract has) — that must always
come from the internal corpus via Chroma.

The brief leaves the search provider unspecified, and adding a live search API is
extra signup/cost burden with no bearing on the CRAG architecture being demonstrated.
This is implemented as a small local glossary instead: it exercises the same
architectural boundary (external general knowledge, clearly separated from and never
blended with confidential contract content) without needing another API key. Swap
lookup_general_definition() for a real search API (e.g. Tavily, Serper, Bing) call in
production — the call site in crag/corrective.py does not need to change.
"""

GLOSSARY: dict[str, str] = {
    "force majeure": (
        "A contract clause that excuses a party from performance when an "
        "extraordinary event beyond its control (e.g. war, natural disaster, "
        "government action) prevents performance."
    ),
    "liability cap": (
        "A limitation of liability clause that sets the maximum amount one party can "
        "be required to pay the other for claims arising under the contract."
    ),
    "limitation of liability": (
        "A clause limiting the types or amount of damages a party can recover, "
        "commonly excluding consequential/indirect damages and/or capping total "
        "liability at a fixed sum or multiple of contract value."
    ),
    "indemnification": (
        "An obligation for one party to compensate the other for specified losses, "
        "damages, or claims, often from third parties, arising from the indemnifying "
        "party's acts or breach."
    ),
    "knock-for-knock": (
        "A mutual indemnity arrangement, common in oilfield services contracts, "
        "where each party is responsible for injury to its own personnel and damage "
        "to its own property regardless of fault."
    ),
    "governing law": (
        "The clause specifying which jurisdiction's laws will be used to interpret "
        "and enforce the contract."
    ),
    "termination for convenience": (
        "A clause allowing a party to end the contract without cause, typically "
        "subject to a notice period and/or a termination fee."
    ),
    "termination for cause": (
        "A clause allowing a party to end the contract due to the other party's "
        "material breach, typically after a cure period."
    ),
    "confidentiality": (
        "A clause obligating the parties to keep specified information private and "
        "restrict its disclosure to third parties."
    ),
    "pandemic": (
        "In force majeure clauses, whether a pandemic/epidemic is a qualifying "
        "excusing event depends entirely on the specific clause language — it is "
        "never implied by default and must be checked contract by contract."
    ),
    "warranty": (
        "A contractual assurance about the quality, performance, or condition of "
        "goods or services, typically for a defined warranty period."
    ),
    "retention": (
        "A percentage of each payment withheld until a milestone (e.g. final "
        "acceptance or commissioning) is met, used as a performance incentive."
    ),
    "day rate": (
        "A fixed daily fee charged for equipment, crew, or services, common in "
        "drilling and well services contracts."
    ),
    "standby rate": (
        "A reduced day rate charged while equipment or crew is idle and available "
        "but not actively working, e.g. during weather delays."
    ),
}


def lookup_general_definition(term_or_query: str) -> str | None:
    """Fuzzy keyword match against the local glossary. Returns None if nothing in the
    glossary is relevant — callers must not fabricate an answer in that case."""
    query_lower = term_or_query.lower()
    for term, definition in GLOSSARY.items():
        if term in query_lower:
            return f"[General definition, not contract-specific] {term.title()}: {definition}"
    return None
