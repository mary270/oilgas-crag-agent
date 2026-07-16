"""Builds a labeled dataset for the CRAG relevance-grading task.

Pairs template questions (one per common clause topic) against chunks from the
Phase 1 corpus, then labels each pair using the existing LLM grader
(crag/grader.py) as a teacher. This is knowledge distillation: the goal is a
small, fast/cheap model (ml/train_baseline.py, ml/train_finetune.py) that
approximates the LLM grader's judgment on this narrow 3-class task, at a fraction
of the latency/cost — a genuine "model optimisation" story, not just a metrics
exercise.

Run from the project root (requires GROQ_API_KEY in .env — this makes ~450 LLM
calls, budget 10-20 minutes):
    venv\\Scripts\\python.exe -m ml.build_dataset
"""

import json
import random
from pathlib import Path

import pandas as pd

from crag.grader import grade_chunk
from ingestion.chunker import chunk_contract

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "data" / "contracts"
OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "grading_dataset.csv"

# One question template per common clause topic, matched against clause headings
# via a simple keyword — deliberately broad coverage of the topics the corpus was
# built around (see data/contracts/MANIFEST.md).
TOPICS = {
    "liability cap": "LIABILITY",
    "force majeure and pandemic coverage": "FORCE MAJEURE",
    "indemnification obligations": "INDEMNIF",
    "termination terms": "TERMINATION",
    "insurance requirements": "INSURANCE",
    "governing law": "GOVERNING LAW",
    "payment terms": "PAYMENT",
    "confidentiality obligations": "CONFIDENTIAL",
}

random.seed(42)


def load_all_chunks() -> list[dict]:
    chunks = []
    for txt_path in sorted(CONTRACTS_DIR.glob("*.txt")):
        json_path = txt_path.with_suffix(".json")
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        text = txt_path.read_text(encoding="utf-8")
        for clause in chunk_contract(text):
            chunks.append(
                {
                    "source_file": txt_path.stem,
                    "supplier": metadata["supplier"],
                    "clause_id": clause.clause_id,
                    "heading": clause.heading,
                    "text": clause.text,
                }
            )
    return chunks


def build_pairs(chunks: list[dict]) -> list[tuple[str, dict]]:
    """For each contract and topic: pair the topic question with its own matching
    clause (if any — a likely Correct/Ambiguous case), one mismatched clause from
    the same contract, and one clause from a different, randomly chosen contract
    (both likely Incorrect — hard negatives)."""
    by_contract: dict[str, list[dict]] = {}
    for c in chunks:
        by_contract.setdefault(c["source_file"], []).append(c)
    contract_files = list(by_contract.keys())

    pairs = []
    for source_file, contract_chunks in by_contract.items():
        supplier = contract_chunks[0]["supplier"]
        for topic_phrase, keyword in TOPICS.items():
            query = f"What is/are the {topic_phrase} in the {supplier} agreement?"
            matching = [c for c in contract_chunks if keyword in c["heading"].upper()]
            others_same = [c for c in contract_chunks if keyword not in c["heading"].upper()]

            for chunk in matching:
                pairs.append((query, chunk))
            if others_same:
                pairs.append((query, random.choice(others_same)))

            other_file = random.choice([f for f in contract_files if f != source_file])
            pairs.append((query, random.choice(by_contract[other_file])))

    return pairs


def main() -> None:
    chunks = load_all_chunks()
    pairs = build_pairs(chunks)
    print(f"Generated {len(pairs)} (query, chunk) pairs to label via the LLM grader")

    rows = []
    for i, (query, chunk) in enumerate(pairs):
        try:
            grade = grade_chunk(query, chunk["text"])
        except Exception as e:  # noqa: BLE001 - skip a bad pair, don't lose the run
            print(f"  [{i + 1}/{len(pairs)}] grading failed, skipping: {e}")
            continue

        rows.append(
            {
                "query": query,
                "chunk_text": chunk["text"],
                "source_file": chunk["source_file"],
                "clause_id": chunk["clause_id"],
                "heading": chunk["heading"],
                "label": grade.relevance,
            }
        )
        if (i + 1) % 25 == 0:
            print(f"  labeled {i + 1}/{len(pairs)}")
            OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(OUTPUT_PATH, index=False)  # checkpoint

    df = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(df)} labeled examples to {OUTPUT_PATH}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
