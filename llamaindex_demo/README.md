# LlamaIndex: evaluated, not just avoided

Not part of the original 8-phase brief, and not used as this project's production
retrieval path (that's `ingestion/store.py` + raw ChromaDB — see the main README for
why). Added to demonstrate genuine familiarity with LlamaIndex specifically, since
it's named in the target job posting alongside LangChain/LangGraph. The point isn't
"we know the import statement" — it's a real, evidenced comparison against the
project's actual production chunking choice, run on the same 18-contract corpus with
the same embedding model.

## The experiment

Two scripts, same corpus, same embedding model (`all-MiniLM-L6-v2`), same 3 test
queries — only the chunking strategy differs:

- **`naive_chunking.py`** — LlamaIndex's `SimpleDirectoryReader` +
  `SentenceSplitter` at **library defaults** (chunk_size=1024 tokens,
  chunk_overlap=200), deliberately *not* hand-tuned — "what you get if you point
  LlamaIndex at this corpus without customizing anything."
- **`clause_aware_chunking.py`** — LlamaIndex's `TextNode`/`VectorStoreIndex`
  abstractions, but fed nodes built from the project's actual clause-boundary
  chunker (`ingestion/chunker.py`) instead of LlamaIndex's generic splitter.

## Result: a real, specific failure mode, not a vague preference

```
naive_chunking.py:        SentenceSplitter produced 18 nodes from 18 documents
                           node sizes: min=2704  max=4417  avg=3151 chars

clause_aware_chunking.py: Clause-boundary chunker produced 234 nodes
                           node sizes: min=49  max=1018  avg=222 chars
```

**Every contract collapsed into exactly one node.** This project's contracts (each
~2,700-4,400 characters) are shorter than LlamaIndex's default 1024-token
(~4,000-character) chunk size, so the "chunker" did nothing — each retrieved
"chunk" is an entire contract, not a clause.

That's not just imprecise, it's a structural mismatch with this project's whole
design: CRAG's grader (`crag/grader.py`) grades retrieval *per chunk*, and the
citation verifier (`crag/citation_verify.py`) checks that a *specific clause's
text* supports a *specific claim*. Neither works if "the chunk" is an entire
39-clause contract — there's no clause-level citation to check anymore.

The retrieval scores confirm it concretely. Same query, same embedding model:

| Query | Naive (whole-contract) top score | Clause-aware top score |
|---|---|---|
| Falcon liability cap | 0.634 (score for a *different, wrong* contract's full text) | 0.830 (exact right clause: `05_falcon_well_intervention::6 LIMITATION OF LIABILITY`) |
| Vantage liability cap | 0.610 | 0.771 (exact right clause — and correctly surfaces the `[RESERVED...]` text) |

Once fed clause-boundary nodes, LlamaIndex's retriever performs identically to the
project's production Chroma pipeline (234 nodes either way, since it's the literal
same chunker function) — confirming the gap above is entirely about chunking
strategy, not the framework itself.

## Why this project still doesn't use LlamaIndex for the production path

Not "LlamaIndex is bad" — the clause-aware version above proves it works fine once
given the right input. The real reasons this project kept a raw ChromaDB client
over `ingestion/store.py`:

1. **The chunker is the interesting part, and it's framework-independent.** The
   clause-boundary logic (`ingestion/chunker.py`) is ~60 lines of regex, not
   something LlamaIndex's `NodeParser` abstraction adds much value wrapping for a
   project this size — it would add an abstraction layer without reducing the
   amount of custom code needed.
2. **Fewer moving parts for a fixed, small, single-purpose corpus.** LlamaIndex's
   value is strongest with heterogeneous data sources, agentic multi-index
   composition, or swappable storage/query backends — this project has one corpus,
   one query shape, and needs the state machine's node-by-node visibility
   (`graph/nodes.py`) more than an index-composition layer.
3. **Direct Chroma access keeps the CRAG correction logic simple to reason about
   and unit-test** (see `crag/pipeline.py`'s history of direct, fast iteration in
   Phases 3-5) — adding a second framework's retriever abstraction in between would
   have meant translating between two node/document representations for no
   retrieval-quality gain, per the experiment above.

## Setup

```
pip install llama-index-core llama-index-embeddings-huggingface
venv\Scripts\python.exe -m llamaindex_demo.naive_chunking
venv\Scripts\python.exe -m llamaindex_demo.clause_aware_chunking
```
