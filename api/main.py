"""FastAPI service: POST /query (backed by the Phase 4/5 LangGraph CRAG state
machine), POST /ingest (Phase 2), GET /health."""

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from graph.build import build_graph
from ingestion.chunker import chunk_contract
from ingestion.store import upsert_clauses

app = FastAPI(title="Oil & Gas Contract CRAG Agent")

_graph = None


def get_graph():
    """Lazily build and cache the compiled graph — building it eagerly at import
    time would require GROQ_API_KEY just to start the server, even for requests
    that only hit /ingest or /health."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


class IngestRequest(BaseModel):
    filename: str
    text: str
    supplier: str
    contract_type: str
    date: str


class IngestResponse(BaseModel):
    file_stem: str
    chunks_ingested: int
    clause_ids: list[str]


@app.post("/ingest", response_model=IngestResponse)
def ingest_contract(req: IngestRequest) -> IngestResponse:
    file_stem = Path(req.filename).stem
    clauses = chunk_contract(req.text)
    metadata = {
        "supplier": req.supplier,
        "contract_type": req.contract_type,
        "date": req.date,
    }
    ids = upsert_clauses(file_stem, metadata, clauses)
    return IngestResponse(file_stem=file_stem, chunks_ingested=len(ids), clause_ids=ids)


class QueryFilters(BaseModel):
    supplier: str | None = None
    contract_type: str | None = None


class QueryRequest(BaseModel):
    question: str
    filters: QueryFilters | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    unsupported_claims: list[dict]
    correction_path_taken: list[str]
    route: str


@app.post("/query", response_model=QueryResponse)
def query_contracts(req: QueryRequest) -> QueryResponse:
    filters = req.filters.model_dump(exclude_none=True) if req.filters else None
    initial_state = {
        "query": req.question,
        "filters": filters,
        "n_results": 3,
        "retrieved_docs": [],
        "grades": [],
        "route": "",
        "corrected_docs": [],
        "rewritten_query": None,
        "glossary_hit": None,
        "answer": "",
        "citations": [],
        "unsupported_claims": [],
        "correction_path_taken": [],
    }
    final_state = get_graph().invoke(initial_state)
    return QueryResponse(
        answer=final_state["answer"],
        citations=final_state["citations"],
        unsupported_claims=final_state["unsupported_claims"],
        correction_path_taken=final_state["correction_path_taken"],
        route=final_state["route"],
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
