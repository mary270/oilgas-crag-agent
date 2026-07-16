"""Round 2 of ambiguous-class oversampling, focused only on the two chunks that
round 1 proved actually grade 'ambiguous' reliably on a single-chunk basis
(Northstar's blank liability amount, Petrotech's unattached-schedule cross-
reference). Sterling's and Redrock's ambiguity only emerges from comparing two
chunks together (see crag/pipeline.py's Ambiguous branch, which combines multiple
chunks) — not something a single (query, chunk) classifier can ever learn, so
round 1 correctly showed they don't produce ambiguous labels individually and
there's no point spending more calls chasing that.

Run from the project root (requires GROQ_API_KEY):
    venv\\Scripts\\python.exe -m ml.augment_ambiguous_round2
"""

from pathlib import Path

import pandas as pd

from crag.grader import grade_chunk
from ingestion.store import get_collection

DATASET_PATH = Path(__file__).resolve().parent / "data" / "grading_dataset.csv"

TARGETS = [
    (
        "09_northstar_pipeline_maintenance",
        "6",
        [
            "What amount is the contractor liable for?",
            "What is the dollar figure for the liability cap?",
            "Does this clause specify a liability cap amount?",
            "What is the aggregate liability limit in dollars?",
            "Can you tell me the exact liability cap figure?",
            "What is the cap on damages under this agreement?",
            "How is the liability cap determined under this contract?",
            "What is the limitation of liability amount?",
            "Is the liability cap a fixed dollar amount?",
            "What number is specified for the liability limit?",
        ],
    ),
    (
        "03_petrotech_equipment_supply",
        "6",
        [
            "What amount is the supplier liable for?",
            "What is the dollar figure for the liability cap?",
            "Does this clause specify a liability cap amount?",
            "What is the aggregate liability limit in dollars?",
            "Can you tell me the exact liability cap figure?",
            "What is the cap on damages under this agreement?",
            "How is the liability cap determined under this contract?",
            "What is the limitation of liability amount?",
            "Is the liability cap a fixed dollar amount?",
            "What number is specified for the liability limit?",
        ],
    ),
]


def main() -> None:
    collection = get_collection()
    rows = []

    for source_file, clause_id, questions in TARGETS:
        result = collection.get(ids=[f"{source_file}::{clause_id}"])
        chunk_text = result["documents"][0]
        heading = result["metadatas"][0]["clause_heading"]

        for query in questions:
            try:
                grade = grade_chunk(query, chunk_text)
            except Exception as e:  # noqa: BLE001
                print(f"  grading failed for {source_file}::{clause_id} / {query!r}: {e}")
                continue
            rows.append(
                {
                    "query": query,
                    "chunk_text": chunk_text,
                    "source_file": source_file,
                    "clause_id": clause_id,
                    "heading": heading,
                    "label": grade.relevance,
                }
            )
            print(f"  {source_file}::{clause_id} / {query!r} -> {grade.relevance}")

    new_df = pd.DataFrame(rows)
    existing_df = pd.read_csv(DATASET_PATH)
    combined = pd.concat([existing_df, new_df], ignore_index=True)
    combined.to_csv(DATASET_PATH, index=False)

    print(f"\nAdded {len(new_df)} more augmented examples. New totals:")
    print(combined["label"].value_counts())


if __name__ == "__main__":
    main()
