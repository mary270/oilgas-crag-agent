"""Chroma vector store for the contract corpus.

Uses Chroma's built-in default embedding function (a local ONNX build of
all-MiniLM-L6-v2, bundled with chromadb, no API key or GPU required) so the whole
pipeline runs offline. Swap in a different embedding_function on get_collection() to
move to OpenAI/Anthropic-compatible embeddings later without touching chunking or
ingestion logic.

Two deployment topologies, picked at runtime via CHROMA_HOST:
- Local dev (CHROMA_HOST unset): embedded PersistentClient, data in ./chroma/. No
  separate server to run — this is what Phases 2-6 were built and tested against.
- Docker Compose (CHROMA_HOST=chroma, set in docker-compose.yml): HttpClient talking
  to Chroma running as its own container/service, per the brief's Phase 7
  recommendation to run Chroma as a separate persistent service rather than
  embedded, to demonstrate real deployment topology.
"""

import os
from pathlib import Path

import chromadb

CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma"
COLLECTION_NAME = "contracts"

CHROMA_HOST = os.environ.get("CHROMA_HOST")
CHROMA_PORT = int(os.environ.get("CHROMA_PORT", "8000"))

_client: chromadb.ClientAPI | None = None


def get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        settings = chromadb.Settings(anonymized_telemetry=False)
        if CHROMA_HOST:
            _client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT, settings=settings)
        else:
            _client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=settings)
    return _client


def get_collection():
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_clauses(file_stem: str, metadata: dict, clauses: list) -> list[str]:
    """Embed and upsert clause chunks for one contract. Returns the chunk ids used."""
    if not clauses:
        return []

    collection = get_collection()
    ids = [f"{file_stem}::{clause.clause_id}" for clause in clauses]
    documents = [clause.text for clause in clauses]
    metadatas = [
        {
            "source_file": file_stem,
            "supplier": metadata["supplier"],
            "contract_type": metadata["contract_type"],
            "date": metadata["date"],
            "clause_id": clause.clause_id,
            "clause_heading": clause.heading,
        }
        for clause in clauses
    ]
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return ids
