# Oil & Gas Contract Analysis Agent — CRAG Pipeline

Agentic, self-correcting RAG (CRAG) demo for querying oil & gas procurement contracts.
See `data/contracts/MANIFEST.md` for the ground-truth quality map of the synthetic
corpus used in later phases, and `DEMO_SCRIPT.md` for a recorded-walkthrough script.

## Why CRAG instead of a plain RAG + RAGAS eval

RAGAS scores a pipeline's output *after the fact*. CRAG corrects retrieval quality
*inline, before generation* — which matters more in a domain where a wrong clause
citation is a real compliance/legal risk. CRAG's three-way retrieval grade
(Correct/Incorrect/Ambiguous) maps directly onto how contract clauses actually fail
in this corpus: some need exact-match retrieval (a clean liability cap), some need
broader re-querying (a topic the clause never addresses), some are genuinely
unresolvable from the text and the system should say so rather than guess (a cap
deferred to an unattached schedule, or two conflicting figures in the same
document). This is a system-design choice, not just running an eval suite after the
fact — see `DEMO_SCRIPT.md` for the three example queries that exercise each branch.

## Status

- [x] Phase 1 — Synthetic contract corpus (`data/contracts/`)
- [x] Phase 2 — Ingestion pipeline
- [x] Phase 3 — CRAG retrieval grader
- [x] Phase 4 — LangGraph state machine
- [x] Phase 5 — Synthesis + citation verification
- [x] Phase 6 — FastAPI service
- [x] Phase 7 — Dockerize
- [x] Phase 8 — Demo script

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

## Phase 5 — Synthesis + Citation Verification

Phase 4 already had a working `synthesize` node and a structural-only
`verify_citations` placeholder. Phase 5 deepens both, per the brief:

- **Tighter citation format.** The synthesis prompt (`graph/nodes.py`) now cites in
  the brief's exact `[Supplier X, Section 4.2]` form, and — after testing surfaced
  precision problems (below) — explicitly instructs the model to place each citation
  at the END of the single sentence it supports, one citation per fact, never
  bundling multiple facts under one trailing citation.
- **Real entailment check** (`crag/citation_verify.py`): `extract_claim_citation_pairs()`
  pairs each `[citation]` with the claim it supports, then `check_entailment()` (Groq
  grader tier, structured output) judges whether the cited chunk's text actually
  backs that specific claim — not just whether the citation points at a real chunk.
  Distinguishes two failure modes: citation matches no chunk at all, vs. citation
  matches a chunk whose text doesn't support the claim. Both get flagged in
  `unsupported_claims` with a reason, never silently passed.
- **Shared structured-output helper**: extracted the `with_structured_output` +
  manual-JSON-fallback pattern out of `crag/grader.py` into `crag/llm.py:invoke_structured()`,
  since the new entailment checker needed the exact same fallback behavior — Phase 3's
  grader now uses the shared helper too, removing the duplication.

**Two real findings from testing, both kept rather than hidden:**

1. *Claim-citation pairing is genuinely tricky to get right from free text.* An
   early version paired a citation with ALL the text since the previous citation,
   which conflated multiple unrelated sentences into one "claim" and produced
   false-positive unsupported flags (e.g. a Section 8 citation got blamed for a
   gross-negligence exception that actually belonged to Section 6). Fixed by taking
   only the last sentence before each citation, combined with the tighter synthesis
   prompt — verified directly with a fabricated over-claim (see
   `crag/citation_verify.py`'s docstring test) and confirmed clean on all three demo
   branches afterward.
2. *The entailment checker sometimes misjudges NEGATIVE claims.* On the Incorrect
   branch, the answer states "the agreement does not explicitly mention pandemics"
   [Vantage Energy Logistics LLC, Section 9] — a true, well-supported claim (the
   clause lists specific covered events and pandemics isn't among them) — but the 8B
   entailment model sometimes flags it as unsupported, reasoning only about what the
   clause DOES say rather than confirming the absence the claim is actually about.
   Reproduced consistently across repeated runs, so this is a real model behavior,
   not noise. Verifying a negative/absence claim is a different (arguably harder)
   task than verifying a stated fact, and a larger entailment model or an
   absence-aware prompt would likely fix it — a good tradeoff to raise in the
   interview alongside Phase 3's ambiguous-vs-incorrect grader finding: the
   small/fast model tier saves cost and latency but needs more careful handling at
   the edges than the 70B tier would.
- `graph/demo_phase5.py` runs the three branch queries end-to-end and prints
  verified citations plus any flagged unsupported claims:
  `venv\Scripts\python.exe -m graph.demo_phase5`.

## Phase 6 — FastAPI Service

`api/main.py` now exposes the full service:

- **`POST /query`** — `{"question": str, "filters": {"supplier": str?, "contract_type": str?}}`
  → `{"answer", "citations", "unsupported_claims", "correction_path_taken", "route"}`.
  Runs the question through the compiled LangGraph (`graph/build.py`) end to end.
  Both `filters` and its two keys are optional. Including `correction_path_taken`
  and `route` in the response is exactly the brief's point: the CRAG correction
  mechanism is demonstrable by calling the API, not just by reading server logs.
- **`POST /ingest`** — unchanged from Phase 2.
- **`GET /health`** — liveness check.

**Filter generalization required for this phase:** Phases 3-5 only ever filtered by
a single `supplier` string. The brief's `/query` schema needs both `supplier` AND
`contract_type` filterable together, so `CragState.supplier` became
`CragState.filters: dict[str, str] | None`, and `graph/nodes.py:_where_for()` now
builds a Chroma-compatible `where` clause from however many filter keys are set —
Chroma requires an explicit `{"$and": [...]}` to combine 2+ conditions, a flat
multi-key dict is not valid `where` syntax there. Verified directly against the live
collection with both a single-key and a combined `$and` filter before wiring it into
the API.

The graph is built lazily on first `/query` call (`api/main.py:get_graph()`), not at
import time — so the server still starts and serves `/ingest`/`/health` even without
`GROQ_API_KEY` set; only `/query` requires it.

Live-tested with a running server: `/health` returns 200; `/query` verified with a
single filter, a combined `supplier`+`contract_type` filter, and no filter at all,
all returning correct routes/citations/traces; `/ingest` re-verified as a regression
check (ingested and then cleaned up a throwaway test contract).

## Phase 7 — Dockerize

**Docker Desktop was broken on this machine** (its own WSL2/containerd storage
corrupted independently of this repo — `docker images` itself failed with a
filesystem I/O error, and a restart + zombie-process cleanup didn't recover it).
Rather than deliver Phase 7 untested, the full stack was actually built and run
using **Podman** as a drop-in alternative: its own separate VM (untouched by Docker
Desktop's corruption), rootful mode (needed — rootless hit a cgroup permission
error under `docker buildx`), native `podman build`/`podman run` instead of
`docker compose` (a stale `buildx_buildkit_default` container from an earlier
rootless attempt kept hanging health checks even after switching to rootful — native
podman build sidesteps buildx entirely). No changes to `Dockerfile` or
`docker-compose.yml` were needed for this — they're the deliverables either way;
Podman was just the tool used to prove they work on this machine right now.

**Live-verified end to end:** built `oilgas-crag-agent-api` from the `Dockerfile`
with no errors (confirms `chromadb`/`langgraph`/etc. install cleanly on Linux —
the cp312-wheel gap from Phase 2 was Windows-specific, non-issue in the container);
ran the `chroma` and `api` containers on a shared network exactly matching
`docker-compose.yml`'s topology; `GET /health` returned 200; ran
`python -m ingestion.ingest` inside the `api` container against the *empty*
containerized Chroma and got the same 234 chunks across 18 contracts as local dev;
`POST /query` returned a correct `correct`-route answer with a verified citation,
identical in shape to the local-dev response from Phase 6.

- **`Dockerfile`** — single image for the FastAPI app, `python:3.11-slim` (matching
  the local venv), installs `requirements.txt`, runs `uvicorn api.main:app` on 8000.
- **`docker-compose.yml`** — two services, per the brief's explicit recommendation to
  run Chroma as its own persistent service rather than embedded, to demonstrate
  deployment topology:
  - `chroma`: official `chromadb/chroma:0.5.23` image — pinned to the exact version
    installed locally (`chromadb==0.5.23` in `requirements.txt`), not `:latest`,
    because Chroma's HTTP API has changed across major versions and a client/server
    mismatch would break silently. Named volume `chroma_data` for persistence.
  - `api`: builds from the `Dockerfile`, `depends_on: chroma`, reads `GROQ_API_KEY`
    (and optional model overrides) from `.env` via `env_file`, and gets
    `CHROMA_HOST=chroma`/`CHROMA_PORT=8000` from compose `environment:` — these two
    are infrastructure wiring, not user secrets, so they don't belong in `.env`.
- **`ingestion/store.py`** now picks its Chroma client at runtime based on
  `CHROMA_HOST`: unset → the embedded `PersistentClient` used by local dev in
  Phases 2-6 (unchanged, still verified working); set (by `docker-compose.yml`) →
  `HttpClient` talking to the `chroma` container. Same ingestion/query code path
  either way — only the client construction branches.
- **`.dockerignore`** excludes `.env`, `venv/`, `chroma/` (the local embedded data
  dir — the containerized Chroma starts empty and needs its own ingestion run), and
  `.git`.

**To run it** (with a healthy Docker Desktop, or Podman with `$Env:DOCKER_HOST`
pointed at its machine pipe — see `docker compose` docs for Podman equivalence):
```
docker compose up --build -d
docker compose exec api python -m ingestion.ingest   # populate the fresh Chroma container
curl http://localhost:8000/health
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "What is the liability cap in the Falcon Well Services well intervention agreement?", "filters": {"supplier": "Falcon Well Services"}}'
```

## Frontend (React)

`frontend/` — React + Vite + Tailwind CSS v4 single-page UI on top of the FastAPI
backend, so the CRAG mechanism is demonstrable by clicking through the browser, not
just curling the API. Not part of the original 8-phase brief; added afterward.

```
cd frontend
npm install
npm run dev          # http://localhost:5173, expects the API at :8000
```

Copy `frontend/.env.example` to `frontend/.env` to point at a different API URL.
The backend needs `GET /filters` (added alongside this — scans
`data/contracts/*.json` for distinct supplier/contract_type values) and CORS enabled
for `localhost:5173` (both in `api/main.py`).

- **`QueryForm`** — question textarea, supplier/contract-type filter dropdowns
  (populated from `/filters`), and three "Try: X branch" buttons that one-click fill
  in the exact three queries from `DEMO_SCRIPT.md`/`MANIFEST.md`.
- **`RouteBadge`** — color-coded Correct/Incorrect/Ambiguous badge with a one-line
  explanation of what that route means.
- **`AnswerView`** — renders the synthesized answer with inline `[Supplier, Section
  X]` citations as color-coded pills: green if the Phase 5 entailment check verified
  it, red if it was flagged unsupported — the citation-verification step made
  visible, not just present in the API response. Flagged claims also get their own
  callout with the reason.
- **`TraceView`** — the full `correction_path_taken` log as a collapsible,
  color-coded step list (one color per node: retrieve/grade/route branch/synthesize/
  verify_citations) — this is the brief's "make the correction visible, not a black
  box" goal, now visual instead of raw log text.

Live-verified in an actual browser (via Vite + FastAPI dev servers, both started
through the project's `launch.json`): all three example buttons produce their
expected route, the citation pills render with correct verified/unsupported
coloring, and the Incorrect-branch example visibly surfaces the Phase 5 negative-
claim entailment finding (one citation shown both as flagged and verified, because
two different claims were attached to it with two different entailment outcomes —
expected behavior, not a bug, per the note in `crag/citation_verify.py`).

## ML: fine-tuning an alternative grader (PyTorch + scikit-learn)

Also not part of the original brief — added to round out classical ML/fine-tuning
skills alongside the GenAI/RAG work. Full details, results, and honest limitations
in `ml/README.md`; summary:

- Built a labeled dataset for the CRAG grading task by distilling the existing LLM
  grader's judgments onto ~477 (query, chunk) pairs generated from the corpus, then
  trained two alternative graders: a scikit-learn TF-IDF + Logistic Regression
  baseline, and a `distilbert-base-uncased` model fine-tuned with a **manual
  PyTorch training loop** (not the high-level `Trainer` API) on this CPU-only,
  no-GPU machine.
- All three graders (baseline / fine-tuned / original LLM) evaluated on the
  identical held-out test set: the fine-tuned model recovers ~79% of the LLM
  grader's accuracy (77.8% vs 98.6%) at **~22x lower latency** (235ms vs 5.3s) and
  zero per-call API cost — a genuine latency/cost/accuracy tradeoff, not just a
  training exercise.
- Wired in as a real swappable backend, not just a notebook metric:
  `GRADER_BACKEND=finetuned` (default `llm`) in `crag/grader.py`, verified working
  end-to-end through the actual LangGraph pipeline.
- Along the way: the first labeling pass produced only 1 ambiguous-class example
  out of 431 (the corpus only has 4 contracts with a genuinely ambiguous clause);
  fixed with targeted paraphrase oversampling, and documented why two of those four
  contracts' ambiguity could never be learned by a single-chunk classifier in the
  first place (their ambiguity only emerges from comparing two chunks together,
  which is what `crag/pipeline.py`'s Ambiguous branch does and a per-chunk
  classifier structurally cannot).

## LlamaIndex: evaluated, not just skipped

Also not part of the original brief; also named in the target job posting. Full
writeup in `llamaindex_demo/README.md`; summary: rather than bolt LlamaIndex onto
the production path for a checkbox, ran a real side-by-side experiment on the same
corpus and embedding model — LlamaIndex's `SentenceSplitter` at library defaults
(1024-token chunks) collapsed **every one of the 18 contracts into a single node**,
since these contracts are shorter than the default chunk size. That's a structural
mismatch with this project's whole design (CRAG grades per-chunk, citation
verification checks a specific clause's text against a specific claim) — confirmed
concretely by retrieval scores dropping from 0.83 to 0.63 on the same query.
Re-ran LlamaIndex fed with the project's own clause-boundary chunker instead
(`ingestion/chunker.py`) and it performs identically to the production Chroma
pipeline once given the right input — proving the gap is about chunking strategy,
not the framework. `llamaindex_demo/README.md` lays out the specific reasons the
production path still doesn't use LlamaIndex for this project's scale (a single
fixed small corpus, one query shape) rather than a vague "we didn't need it."

