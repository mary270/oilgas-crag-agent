"""Groq configuration. Loads GROQ_API_KEY from .env — never hardcode a key here."""

import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# Defaults verified live against groq.models.list() as of 2026-07 — see
# crag/llm.py:list_available_models(). Groq's lineup changes over time, so these are
# read from env first and only fall back to the last-verified names; re-run
# list_available_models() if a call starts failing with a "model not found" error.
GROQ_GRADER_MODEL = os.environ.get("GROQ_GRADER_MODEL", "llama-3.1-8b-instant")
GROQ_SYNTHESIS_MODEL = os.environ.get("GROQ_SYNTHESIS_MODEL", "llama-3.3-70b-versatile")

# "llm" (default) grades every chunk with the Groq LLM above — highest accuracy
# (~99% macro-F1 against its own labels, see ml/evaluate.py) but ~5s/prediction and
# a per-call API cost. "finetuned" uses the distilbert classifier trained in
# ml/train_finetune.py instead — ~22x lower latency, no API cost, at a real accuracy
# tradeoff (~67% macro-F1). See ml/README.md for the full comparison.
GRADER_BACKEND = os.environ.get("GRADER_BACKEND", "llm")
