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
