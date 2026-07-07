# Oil & Gas Contract Analysis Agent — CRAG Pipeline

Agentic, self-correcting RAG (CRAG) demo for querying oil & gas procurement contracts.
See `data/contracts/MANIFEST.md` for the ground-truth quality map of the synthetic
corpus used in later phases.

## Status

- [x] Phase 1 — Synthetic contract corpus (`data/contracts/`)
- [x] Phase 2 — Ingestion pipeline
- [x] Phase 3 — CRAG retrieval grader
- [x] Phase 4 — LangGraph state machine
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

## Setup

```
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.11, not 3.12 — `chroma-hnswlib` 0.7.6 (a hard pin from `chromadb`) has no
published Windows wheel for cp312, only cp311 and earlier, so a 3.12 venv fails to
install without Microsoft C++ Build Tools. 3.11 installs cleanly with prebuilt wheels.

Copy `.env.example` to `.env` and add a free key from console.groq.com as
`GROQ_API_KEY` — required from Phase 3 onward. Never commit `.env` (it's
gitignored); `.env.example` must only ever contain placeholder values.

## Phase 2 — Ingestion Pipeline

- `ingestion/chunker.py` — splits contract text on clause boundaries (numbered
  section headings like `6. LIMITATION OF LIABILITY` or `5.1 PAYMENT TERMS`, plus
  `SCHEDULE`/`EXHIBIT` block headings) instead of fixed-token windows, so a clause
  is never split across two chunks. Text before the first heading becomes a
  `PREAMBLE` chunk. A heading with no body before the next heading (a deliberately
  missing/reserved clause in the corpus) is simply not emitted — that gap is part of
  the corpus's intentional "missing clause" scenario, not a bug.
- `ingestion/store.py` — Chroma `PersistentClient` (local embedded mode, data in
  `./chroma/`, gitignored) using Chroma's bundled default embedding function (a local
  ONNX build of all-MiniLM-L6-v2 — no API key, no GPU, runs offline). Swappable for
  OpenAI/Anthropic-style embeddings later via `get_collection()`'s
  `embedding_function` param without touching chunking or ingestion code.
- `ingestion/ingest.py` — CLI that walks `data/contracts/*.txt` + `.json` sidecars
  and upserts every contract: `venv\Scripts\python.exe -m ingestion.ingest`. Ingested
  234 clause chunks across all 18 contracts (13 each, except Highland at 12 — its
  Force Majeure clause is deliberately omitted — and Sterling at 14, which has a
  Schedule A block on top of its 12 numbered sections).
- `api/main.py` — minimal FastAPI app with `POST /ingest` (accepts
  `filename`/`text`/`supplier`/`contract_type`/`date`, chunks + embeds + upserts,
  returns the chunk ids). `/query` and `/health` are added in Phase 6 once the CRAG
  graph exists to back them.

Metadata stored per chunk: `source_file`, `supplier`, `contract_type`, `date`,
`clause_id`, `clause_heading` — enough for the Phase 3/4 retriever to combine an
exact `where` filter (e.g. by supplier) with semantic ranking, which matters: a
smoke test showed plain semantic search alone does NOT reliably surface the right
supplier's clause when the query names a specific company (e.g. asking about
"Sterling Valve" liability pulled back Continental/Bluewater/Titan clauses instead,
ranked purely on clause-text similarity) — real motivation for the Query Agent's
filter-extraction step in the full pipeline, not just an assumption from the brief.

## Phase 3 — CRAG Retrieval Grader

- `crag/config.py` / `crag/llm.py` — loads `GROQ_API_KEY` from `.env`; two Groq model
  tiers via `ChatGroq` — a small/fast one (`llama-3.1-8b-instant`) for grading and
  query rewriting, a larger one (`llama-3.3-70b-versatile`) reserved for synthesis in
  Phase 5. Both confirmed live via `crag.llm.list_available_models()` (wraps
  `groq.models.list()`) rather than assumed. Every Groq call is wrapped in
  retry-with-exponential-backoff (`tenacity`), logging a warning on rate limits.
- `crag/grader.py` — `RetrievalGrade` Pydantic model
  (`relevance: correct|incorrect|ambiguous`, `reason: str`) scored per retrieved
  chunk via `ChatGroq.with_structured_output`, with a manual strict-prompt +
  JSON-parse-with-retry fallback if structured output fails. `decide_route()` is a
  majority vote across the graded chunks per the CRAG architecture diagram.
- `crag/query_rewrite.py` — small-model LLM call that expands legal/insurance
  synonyms (e.g. "liability cap" → "limitation of liability, maximum liability,
  liability ceiling") for the Incorrect branch's re-query.
- `crag/websearch.py` — the brief's "general clause definition" web-search fallback,
  implemented as a small local glossary (~14 standard contract-law terms) rather
  than a live search API, since no provider was specified and this avoids an extra
  signup for a narrow, rarely-hit fallback path. Clearly labeled as general
  definitions only; the call site in `crag/corrective.py` doesn't care whether the
  answer came from the glossary or a real API, so swapping one in later is a
  one-function change.
- `crag/corrective.py` — the three corrective branches: `refine_correct()` (Correct),
  `corrective_requery()` (Incorrect: rewrite + re-retrieve, glossary only as a last
  resort if re-retrieval is empty), `combine_ambiguous()` (Ambiguous: merge refined +
  corrective chunks, deduped).
- `crag/pipeline.py` — `run_crag_retrieval()` wires retrieve → grade → route → branch
  as plain functions (not a graph yet — that's Phase 4) and returns a
  `correction_path_taken` trace, matching the brief's later `/query` response field.
- `crag/demo_phase3.py` — runs one query per branch end-to-end against live Groq
  calls: `venv\Scripts\python.exe -m crag.demo_phase3`. All three branches verified
  firing correctly; see `data/contracts/MANIFEST.md` for the exact queries and a
  caveat about how initial retrieval top-k affects which branch fires.

**Real finding from testing, not just theory:** the 8B grader model initially
conflated "ambiguous" (clause raises the topic but gives no firm answer — a blank
amount, an unattached cross-reference) with "incorrect" (topic never mentioned at
all). Sharpening the grader prompt with an explicit example fixed it in isolation.
This is a genuine small-model-for-cost tradeoff worth raising in an interview: faster
and cheaper for the grading step, but needs more careful prompting than the 70B tier
would.

## Phase 4 — LangGraph State Machine

`graph/` wires Phase 3's retrieval-correction logic into an actual LangGraph state
machine instead of the plain-function pipeline in `crag/pipeline.py` (which stays as
a lighter-weight callable for anything that doesn't need the full graph):

```
retrieve -> grade -> route (conditional edge)
    -> correct     -> refine_correct     -\
    -> incorrect   -> corrective_incorrect -+-> synthesize -> verify_citations -> END
    -> ambiguous   -> combine_ambiguous   -/
```

- `graph/state.py` — `CragState` TypedDict. `correction_path_taken` uses an additive
  reducer (`Annotated[list[str], operator.add]`) so every node appends its own trace
  lines instead of overwriting the previous node's — this is what makes the
  correction visibly show up as a running log rather than a black box.
- `graph/nodes.py` — every node is a thin wrapper around the exact functions built
  and tested in Phase 3 (`crag/grader.py`, `crag/corrective.py`); `route_decision`
  is the conditional-edge function LangGraph calls after `grade`, reusing
  `decide_route`'s majority-vote logic rather than re-deriving it. Also adds:
  - `synthesize` — a real Groq call (70B tier) over whichever branch's
    `corrected_docs`, prompted to cite `[Supplier, Section X]` inline and to
    surface disagreement/incompleteness explicitly instead of picking a value
    silently. Kept intentionally simple — Phase 5 is where citation formatting and
    answer quality get more scrutiny.
  - `verify_citations` — a lightweight Phase 4 placeholder: regex-extracts every
    bracket citation from the answer and checks it against a retrieved chunk's
    `clause_id`, flagging anything unmatched. This is a real, working check (unit-
    tested directly with a fabricated bad citation, which it correctly flagged) —
    but it only confirms a citation *points at* a real chunk, not that the chunk's
    text actually *supports* the specific claim next to it. Phase 5 replaces it
    with a real entailment check per the brief.
- `graph/build.py` — compiles the `StateGraph` with the conditional routing above.
- `graph/demo_phase4.py` — runs the same three branch queries from Phase 3 through
  the compiled graph end to end: `venv\Scripts\python.exe -m graph.demo_phase4`.

All three branches verified producing a full node-by-node trace, a synthesized
answer with inline citations, and a verified-citations list — e.g. the Incorrect
branch on the Vantage query correctly answers "not explicitly mentioned" and points
to the unexecuted Amendment No. 1 rather than guessing; the Ambiguous branch on the
Petrotech query explicitly states the cap is deferred to an unattached Schedule C
and refuses to invent a number.

