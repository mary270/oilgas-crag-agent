"""Minimal FastAPI service for Phase 2 — ingestion only.

/query and /health are added in Phase 6 once the CRAG graph exists to back them.
"""

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from ingestion.chunker import chunk_contract
from ingestion.store import upsert_clauses

app = FastAPI(title="Oil & Gas Contract CRAG Agent")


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
