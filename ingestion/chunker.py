"""Clause-boundary chunker for procurement contracts.

Splits on numbered section headings (e.g. "6. LIMITATION OF LIABILITY", "5.1 PAYMENT
TERMS") and SCHEDULE/EXHIBIT block headings, rather than fixed token windows. This
keeps each clause intact as a single retrievable unit, which matters for contract QA:
a fixed-size window can split a liability cap sentence across two chunks and neither
chunk alone answers the question.
"""

import re
from dataclasses import dataclass

NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)?)\.?\s+([A-Z][A-Z0-9 ,&/()\-]{2,})$")
BLOCK_HEADING_RE = re.compile(r"^(SCHEDULE|EXHIBIT)\s+([A-Z0-9]+)\b")
DIVIDER_RE = re.compile(r"^-{5,}$")


@dataclass
class Clause:
    clause_id: str
    heading: str
    text: str


def chunk_contract(raw_text: str) -> list[Clause]:
    """Split contract text into Clause chunks keyed by section number or block id.

    Text before the first recognized heading becomes a "PREAMBLE" clause (title,
    contract number, parties/recitals intro). A clause heading with no body before
    the next heading (e.g. a section number skipped or reserved for an unattached
    amendment) is dropped rather than emitted empty, since there is nothing to
    retrieve for it — that gap is itself part of the corpus's deliberate "missing
    clause" scenarios.
    """
    clauses: list[Clause] = []
    current_id = "PREAMBLE"
    current_heading = "Preamble"
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            clauses.append(Clause(current_id, current_heading, text))

    for line in raw_text.splitlines():
        stripped = line.strip()
        if DIVIDER_RE.match(stripped):
            continue

        numbered_match = NUMBERED_HEADING_RE.match(stripped)
        block_match = BLOCK_HEADING_RE.match(stripped)

        if numbered_match:
            flush()
            buffer = []
            current_id = numbered_match.group(1)
            current_heading = numbered_match.group(2).strip()
            continue

        if block_match:
            flush()
            buffer = []
            current_id = f"{block_match.group(1)}_{block_match.group(2)}"
            current_heading = stripped
            continue

        buffer.append(line)

    flush()
    return clauses
