# Demo Script — Oil & Gas Contract CRAG Agent

3-4 minute walkthrough for a Loom recording. Structure: business framing (30s) →
architecture (30s) → live query showing the correction path (90s) → code tour (60s).

## 1. Business framing (30s)

> "Procurement teams at an oil & gas company need to answer questions like 'what's
> the liability cap in the drilling services MSA with Falcon Well Services?' against
> a corpus of supplier contracts. A wrong clause citation here is a real compliance
> and legal risk — so the interesting engineering problem isn't just retrieval, it's
> knowing when retrieval got it wrong and correcting *before* generating an answer,
> not after. That's what CRAG (Corrective RAG) does that a standard RAG pipeline
> doesn't."

## 2. Architecture (30s)

```
Query -> Retrieve (Chroma) -> Grade each chunk (Correct/Incorrect/Ambiguous)
      -> Route:
           Correct   -> refine chunks as-is
           Incorrect -> rewrite query, re-retrieve (+ narrow glossary fallback)
           Ambiguous -> combine refined + re-retrieved
      -> Synthesize answer with [Supplier, Section X] citations
      -> Verify each citation actually entails its claim (flag if not)
```

> "It's a LangGraph state machine, not a linear chain — retrieve, grade, a
> conditional-edge router, three correction branches, synthesize, verify. Every
> node logs a trace line, so the correction is visible end to end, not a black box."

## 3. Live query — one per CRAG branch (90s)

Run via `POST /query` (curl, Postman, or the React frontend once built). Exact LLM
wording varies slightly run to run (synthesis temperature is 0.2, not 0) — the
**route** and overall behavior are what to point at, not the literal text.

### Correct — direct hit, no correction needed

```json
{"question": "What is the liability cap in the Falcon Well Services well intervention agreement?",
 "filters": {"supplier": "Falcon Well Services"}}
```

- `route: "correct"` — 2 of 3 retrieved chunks graded Correct, majority vote wins.
- Answer: *"The liability cap in the Falcon Well Services well intervention
  agreement is USD 2,000,000 [Falcon Well Services, Section 6]."*
- Talking point: citation verified against the actual clause text — this isn't just
  "did retrieval return something," it's "does the cited text support this specific
  claim."

### Incorrect — clause exists but never addresses the topic, forces a re-query

```json
{"question": "Does the Vantage Energy Logistics transport agreement cover pandemics under force majeure?",
 "filters": {"supplier": "Vantage Energy Logistics LLC"}}
```

- `route: "incorrect"` — all 3 retrieved chunks graded Incorrect (Force Majeure
  clause lists specific events, pandemics isn't one of them).
- Query gets rewritten (`"pandemics"` → `"pandemics, epidemics, public health
  emergencies, quarantines..."`) and re-retrieved with a wider net.
- Answer explicitly says the clause doesn't mention pandemics, rather than guessing.
- Talking point: this is the corpus's Vantage contract, which has a genuinely
  *reserved* liability clause (`[RESERVED — see Amendment No. 1...]`) — a
  deliberately planted "missing clause" scenario, not a cherry-picked easy case.

### Ambiguous — clause names the topic but gives no firm answer

```json
{"question": "What is the liability cap in this agreement?",
 "filters": {"supplier": "Petrotech Equipment Co."}}
```

- `route: "ambiguous"` — one chunk graded Correct (insurance limits), one graded
  Ambiguous (liability cap deferred to an unattached Schedule C).
- Answer surfaces both figures and explicitly states the actual cap "cannot be
  determined from the provided clauses" rather than picking one silently.
- Talking point: this is the brief's core design principle in action — the system
  would rather say "I don't know, here's why" than hallucinate a number in a
  compliance-sensitive answer.

## 4. Code structure tour (60s)

```
data/contracts/     18 synthetic contracts + MANIFEST.md (ground-truth quality map)
ingestion/          clause-boundary chunker, Chroma store (embedded or containerized)
crag/               grader, query rewriter, glossary fallback, corrective branches,
                     citation entailment checker — the actual CRAG logic, framework-agnostic
graph/              LangGraph state machine wiring crag/ into retrieve->grade->route->
                     branch->synthesize->verify_citations
api/                FastAPI /query, /ingest, /health
Dockerfile,
docker-compose.yml  FastAPI app + Chroma as its own persistent service (not embedded)
```

> "The `crag/` logic is deliberately separate from the `graph/` orchestration —
> Phase 3 built and tested the grading/correction logic as plain functions first,
> Phase 4 wired the exact same functions into a LangGraph state machine. That
> separation is what made it possible to unit-test the entailment checker directly
> against a fabricated over-claim before ever touching the graph."

## Why CRAG instead of a plain RAG + RAGAS eval (see also README)

RAGAS scores a pipeline's output *after the fact*. CRAG corrects retrieval quality
*inline, before generation* — which matters more here because the failure mode in
this domain is retrieval quality (did we find the right clause, and is it a firm
answer), not generation fluency. The three-way grade (Correct/Incorrect/Ambiguous)
maps directly onto how contract clauses actually fail: some need exact-match
retrieval, some need broader re-querying, some are genuinely unresolvable from the
text and should say so.
