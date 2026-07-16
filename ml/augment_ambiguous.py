"""Targeted oversampling for the 'ambiguous' class.

ml/build_dataset.py's topic-pairing strategy produced only 1 ambiguous example out
of 431 (vs. 273 incorrect / 157 correct) — the corpus only has 4 contracts with a
genuinely ambiguous clause (see data/contracts/MANIFEST.md), so a generic pairing
strategy rarely lands on them. Rather than accept an unusable minority class, this
generates several paraphrased queries against each KNOWN ambiguous clause and labels
them with the same LLM teacher, appending to the existing dataset.

Run from the project root (requires GROQ_API_KEY):
    venv\\Scripts\\python.exe -m ml.augment_ambiguous
"""

from pathlib import Path

import pandas as pd

from crag.grader import grade_chunk
from ingestion.store import get_collection

DATASET_PATH = Path(__file__).resolve().parent / "data" / "grading_dataset.csv"

# (source_file, clause_id, paraphrased questions) for the corpus's known ambiguous
# clauses per data/contracts/MANIFEST.md.
AMBIGUOUS_TARGETS = [
    (
        "03_petrotech_equipment_supply",
        "6",
        [
            "What is the liability cap in this agreement?",
            "What is the maximum liability under this contract?",
            "Is there a liability limit specified here?",
            "What does this agreement say about limitation of liability?",
            "How much is the supplier liable for under this contract?",
            "What is the liability ceiling for Petrotech Equipment Co.?",
        ],
    ),
    (
        "09_northstar_pipeline_maintenance",
        "6",
        [
            "What is the liability cap in this agreement?",
            "What is the maximum liability under this contract?",
            "Is there a liability limit specified here?",
            "What does this agreement say about limitation of liability?",
            "How much is the contractor liable for under this contract?",
            "What is the liability ceiling for Northstar Pipeline Maintenance?",
        ],
    ),
    (
        "14_redrock_drilling_fluids_msa",
        "7",
        [
            "What are the indemnification obligations in this agreement?",
            "Who indemnifies whom under this contract?",
            "What does this agreement say about indemnity for well control incidents?",
            "Are indemnification obligations mutual or one-sided here?",
            "What is the indemnity arrangement between the parties?",
        ],
    ),
    (
        "17_sterling_valve_flow_control_tender",
        "5.2",
        [
            "What is the liability cap in this agreement?",
            "What is the maximum liability under this contract?",
            "Is there a liability limit specified here?",
            "What does this agreement say about limitation of liability?",
            "What is the liability ceiling for Sterling Valve & Flow Control?",
        ],
    ),
    (
        "17_sterling_valve_flow_control_tender",
        "SCHEDULE_A",
        [
            "What is the liability cap in this agreement?",
            "What is the maximum liability under this contract?",
            "What does the commercial terms schedule say about liability?",
            "What is the liability ceiling for Sterling Valve & Flow Control?",
        ],
    ),
]


def main() -> None:
    collection = get_collection()

    rows = []
    for source_file, clause_id, questions in AMBIGUOUS_TARGETS:
        result = collection.get(ids=[f"{source_file}::{clause_id}"])
        if not result["ids"]:
            print(f"skip {source_file}::{clause_id} — not found in the store")
            continue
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

    print(f"\nAdded {len(new_df)} augmented examples. New totals:")
    print(combined["label"].value_counts())


if __name__ == "__main__":
    main()
