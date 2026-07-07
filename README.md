# Oil & Gas Contract Analysis Agent — CRAG Pipeline

Agentic, self-correcting RAG (CRAG) demo for querying oil & gas procurement contracts.
See `data/contracts/MANIFEST.md` for the ground-truth quality map of the synthetic
corpus used in later phases.

## Status

- [x] Phase 1 — Synthetic contract corpus (`data/contracts/`)
- [ ] Phase 2 — Ingestion pipeline
- [ ] Phase 3 — CRAG retrieval grader
- [ ] Phase 4 — LangGraph state machine
- [ ] Phase 5 — Synthesis + citation verification
- [ ] Phase 6 — FastAPI service
- [ ] Phase 7 — Dockerize
- [ ] Phase 8 — Demo script

## Phase 1 — Synthetic Data

18 fictional oil & gas procurement contracts (MSAs, EPC, equipment supply, tender
awards, marine charter, etc.) in `data/contracts/*.txt`, each with a `.json` metadata
sidecar (`supplier`, `contract_type`, `date`). Clause quality is deliberately varied —
11 contracts have clean, direct answers; the rest have ambiguous, conflicting, or
missing clauses (liability caps, force majeure pandemic coverage, indemnification) so
the Phase 3 CRAG grader has real Incorrect/Ambiguous cases to catch, not just easy
hits. Ground-truth quality per contract and suggested demo queries are documented in
`data/contracts/MANIFEST.md`.
