"""LlamaIndex fed with clause-boundary-aware nodes, by reusing the project's
existing chunker (ingestion/chunker.py) instead of LlamaIndex's generic
token-based SentenceSplitter. Demonstrates integrating LlamaIndex's abstractions
(TextNode, VectorStoreIndex, retriever) with custom domain logic, and shows the
retrieval-quality gap this closes relative to llamaindex_demo/naive_chunking.py.

Run from the project root:
    venv\\Scripts\\python.exe -m llamaindex_demo.clause_aware_chunking
"""

import json
from pathlib import Path

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from ingestion.chunker import chunk_contract

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "data" / "contracts"

Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
Settings.llm = None

QUERIES = [
    "What is the liability cap in the Falcon Well Services well intervention agreement?",
    "What is the liability cap in the Vantage Energy Logistics transport agreement?",
    "What is the force majeure clause in the Highland Mud & Chemicals agreement?",
]


def build_index():
    nodes = []
    for txt_path in sorted(CONTRACTS_DIR.glob("*.txt")):
        json_path = txt_path.with_suffix(".json")
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        text = txt_path.read_text(encoding="utf-8")
        for clause in chunk_contract(text):
            nodes.append(
                TextNode(
                    text=clause.text,
                    metadata={
                        "source_file": txt_path.stem,
                        "supplier": metadata["supplier"],
                        "clause_id": clause.clause_id,
                        "clause_heading": clause.heading,
                    },
                )
            )

    print(f"Clause-boundary chunker produced {len(nodes)} nodes")
    node_sizes = [len(n.text) for n in nodes]
    print(f"Node sizes (chars): min={min(node_sizes)} max={max(node_sizes)} avg={sum(node_sizes) / len(node_sizes):.0f}")
    index = VectorStoreIndex(nodes)
    return index


def main() -> None:
    index = build_index()
    retriever = index.as_retriever(similarity_top_k=3)

    for query in QUERIES:
        print(f"\n=== Query: {query} ===")
        results = retriever.retrieve(query)
        for r in results:
            meta = r.node.metadata
            print(f"  score={r.score:.3f}  [{meta['source_file']}::{meta['clause_id']} {meta['clause_heading']}]")
            print(f"    {r.node.text[:200]!r}...")


if __name__ == "__main__":
    main()
