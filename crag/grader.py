"""CRAG retrieval grader: scores each retrieved chunk as correct/incorrect/ambiguous
against the query, before generation ever happens.

Two backends, selected via crag.config.GRADER_BACKEND:
- "llm" (default): Groq LLM-as-judge, highest accuracy, ~5s/prediction + API cost.
- "finetuned": the distilbert classifier trained in ml/train_finetune.py, ~22x
  lower latency and no API cost, at a real accuracy tradeoff. See ml/README.md for
  the full three-way comparison (baseline / fine-tuned / LLM) that motivated
  offering this as a real swappable backend rather than just a training exercise.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from crag.config import GRADER_BACKEND
from crag.llm import get_grader_llm, groq_retry, invoke_structured

FINETUNED_MODEL_DIR = Path(__file__).resolve().parent.parent / "ml" / "models" / "finetuned-grader"
_finetuned_model = None
_finetuned_tokenizer = None


class RetrievalGrade(BaseModel):
    relevance: Literal["correct", "incorrect", "ambiguous"] = Field(
        description="Whether the retrieved clause directly and unambiguously answers the query"
    )
    reason: str = Field(description="One sentence justification for the grade")


GRADER_SYSTEM_PROMPT = """You are a retrieval quality grader for a contract-analysis \
system. Given a user question and one retrieved contract clause, grade whether the \
clause is relevant enough to answer the question.

- "correct": the clause directly and unambiguously answers the question with a
concrete, usable value or statement.
- "incorrect": the clause does not address the question's topic at all (wrong
subject, wrong supplier, or the topic the question asks about is simply never
mentioned anywhere in this clause).
- "ambiguous": the clause DOES address the question's topic by name, but does not
give a concrete, usable answer — e.g. it defers the amount to an attached
schedule/amendment that is missing or unfinished, leaves a blank ("$_______"), says
the term is "under negotiation" or "to be determined", or states two conflicting
figures. If the clause explicitly raises the topic but stops short of a firm answer,
that is "ambiguous", NOT "incorrect" — "incorrect" is reserved for clauses that never
raise the topic in the first place.

Example: question asks for a liability cap. A clause reading "the liability cap of
Supplier shall be as set forth in Schedule C, to be finalized upon a future Change
Order" IS on-topic (it names "liability cap") but gives no number — grade this
"ambiguous", not "incorrect".

Grade strictly against the clause text given — do not use outside knowledge of what a \
typical contract usually says."""


@groq_retry
def _grade_chunk_llm(query: str, chunk_text: str) -> RetrievalGrade:
    llm = get_grader_llm()
    user_prompt = f"Question: {query}\n\nRetrieved clause:\n{chunk_text}"
    return invoke_structured(llm, RetrievalGrade, GRADER_SYSTEM_PROMPT, user_prompt)


def _load_finetuned_model():
    global _finetuned_model, _finetuned_tokenizer
    if _finetuned_model is None:
        import torch  # noqa: F401 - imported lazily so the LLM-only path never needs torch installed
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not FINETUNED_MODEL_DIR.exists():
            raise RuntimeError(
                f"GRADER_BACKEND=finetuned but no model found at {FINETUNED_MODEL_DIR}. "
                "Run ml/train_finetune.py first."
            )
        _finetuned_tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL_DIR)
        _finetuned_model = AutoModelForSequenceClassification.from_pretrained(FINETUNED_MODEL_DIR)
        _finetuned_model.eval()
    return _finetuned_model, _finetuned_tokenizer


def _grade_chunk_finetuned(query: str, chunk_text: str) -> RetrievalGrade:
    import torch

    model, tokenizer = _load_finetuned_model()
    labels = ["correct", "incorrect", "ambiguous"]
    inputs = tokenizer(query, chunk_text, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    relevance = labels[logits.argmax(dim=-1).item()]
    return RetrievalGrade(
        relevance=relevance,
        reason="Predicted by the fine-tuned distilbert classifier (ml/train_finetune.py) — no natural-language "
        "justification available for this backend, see ml/README.md for its accuracy tradeoffs vs the LLM grader.",
    )


def grade_chunk(query: str, chunk_text: str) -> RetrievalGrade:
    if GRADER_BACKEND == "finetuned":
        return _grade_chunk_finetuned(query, chunk_text)
    return _grade_chunk_llm(query, chunk_text)


def grade_chunks(query: str, chunks: list[dict]) -> list[tuple[dict, RetrievalGrade]]:
    """chunks: [{"id":..., "document":..., "metadata":...}, ...] as returned by the
    Chroma store. Grades each chunk independently against the query."""
    return [(chunk, grade_chunk(query, chunk["document"])) for chunk in chunks]


def decide_route(grades: list[RetrievalGrade]) -> Literal["correct", "incorrect", "ambiguous"]:
    """Majority vote across per-chunk grades, per the CRAG architecture: majority
    Correct -> refine; majority Incorrect -> corrective re-retrieval; no clear
    majority (including a plurality of Ambiguous, or a tie) -> combine both."""
    if not grades:
        return "incorrect"
    n = len(grades)
    correct = sum(1 for g in grades if g.relevance == "correct")
    incorrect = sum(1 for g in grades if g.relevance == "incorrect")
    if correct > n / 2:
        return "correct"
    if incorrect > n / 2:
        return "incorrect"
    return "ambiguous"
