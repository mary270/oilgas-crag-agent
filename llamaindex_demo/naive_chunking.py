"""LlamaIndex with its LIBRARY-DEFAULT chunking (SentenceSplitter, chunk_size=1024
tokens / chunk_overlap=200 — no awareness of clause boundaries) over the same
18-contract corpus used everywhere else in this project. This is deliberately NOT
tuned by hand — it's "what you get if you point LlamaIndex at this corpus and don't
customize anything" — the honest baseline to compare against
llamaindex_demo/clause_aware_chunking.py and the project's actual production
chunker (ingestion/chunker.py). See llamaindex_demo/README.md for the comparison
and why the custom chunker was kept as the production choice.

Run from the project root:
    venv\\Scripts\\python.exe -m llamaindex_demo.naive_chunking
"""

from pathlib import Path

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "data" / "contracts"

# Same embedding model family as ingestion/store.py's Chroma default (all-MiniLM-L6-v2)
# so the comparison isolates chunking strategy, not embedding quality.
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
Settings.llm = None  # retrieval-only comparison, no synthesis needed here

QUERIES = [
    "What is the liability cap in the Falcon Well Services well intervention agreement?",
    "What is the liability cap in the Vantage Energy Logistics transport agreement?",
    "What is the force majeure clause in the Highland Mud & Chemicals agreement?",
]


def build_index():
    documents = SimpleDirectoryReader(
        input_files=[str(p) for p in sorted(CONTRACTS_DIR.glob("*.txt"))]
    ).load_data()
    splitter = SentenceSplitter()  # library defaults: chunk_size=1024, chunk_overlap=200
    nodes = splitter.get_nodes_from_documents(documents)
    print(f"SentenceSplitter (defaults) produced {len(nodes)} nodes from {len(documents)} documents")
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
            print(f"  score={r.score:.3f}  chars={len(r.node.text)}")
            print(f"    {r.node.text[:200]!r}...")


if __name__ == "__main__":
    main()
