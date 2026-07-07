"""CLI script: ingest every contract in data/contracts/ into the Chroma collection.

Usage (from project root):
    venv\\Scripts\\python.exe -m ingestion.ingest
"""

import json
from pathlib import Path

from ingestion.chunker import chunk_contract
from ingestion.store import upsert_clauses

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "data" / "contracts"


def ingest_all() -> None:
    total_chunks = 0
    total_files = 0

    for txt_path in sorted(CONTRACTS_DIR.glob("*.txt")):
        json_path = txt_path.with_suffix(".json")
        if not json_path.exists():
            print(f"skip {txt_path.name}: no metadata sidecar")
            continue

        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        text = txt_path.read_text(encoding="utf-8")
        clauses = chunk_contract(text)
        ids = upsert_clauses(txt_path.stem, metadata, clauses)

        total_chunks += len(ids)
        total_files += 1
        print(f"{txt_path.stem}: {len(ids)} clauses")

    print(f"\nIngested {total_files} contracts, {total_chunks} clause chunks total")


if __name__ == "__main__":
    ingest_all()
