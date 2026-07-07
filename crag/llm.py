"""Groq LLM client wrappers: a small/fast tier for grading and query rewriting, a
larger tier for synthesis (Phase 5), retry-with-backoff around every call, and a
utility to check which model ids are actually live on Groq right now.

Groq's model lineup changes over time — do not trust the defaults in crag/config.py
blindly; run list_available_models() and update .env if a call starts failing with a
"model not found"/decommissioned error.
"""

import json
import logging

from groq import Groq
from langchain_groq import ChatGroq
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_exponential

from crag.config import GROQ_API_KEY, GROQ_GRADER_MODEL, GROQ_SYNTHESIS_MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("crag.llm")


def _require_api_key() -> None:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add a free key "
            "from console.groq.com."
        )


def list_available_models() -> list[str]:
    """One-off utility (not called on the hot path): list Groq's currently live
    model ids, to verify GROQ_GRADER_MODEL/GROQ_SYNTHESIS_MODEL are still valid."""
    _require_api_key()
    client = Groq(api_key=GROQ_API_KEY)
    return sorted(m.id for m in client.models.list().data)


def _log_before_retry(retry_state) -> None:
    exc = retry_state.outcome.exception()
    message = str(exc)
    if "rate_limit" in message.lower() or "429" in message:
        logger.warning(
            "Groq rate limit hit, backing off (attempt %d): %s",
            retry_state.attempt_number,
            message,
        )
    else:
        logger.warning(
            "Groq call failed, retrying (attempt %d): %s",
            retry_state.attempt_number,
            message,
        )


groq_retry = retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    before_sleep=_log_before_retry,
)


def get_grader_llm(temperature: float = 0.0) -> ChatGroq:
    """Small/fast model tier — used for CRAG grading and query rewriting, both of
    which are simple classification/reformulation tasks that don't need a 70B model.
    Deliberately cost/latency-aware: this is the tier called once per retrieved
    chunk, so model size directly multiplies cost here."""
    _require_api_key()
    return ChatGroq(model=GROQ_GRADER_MODEL, api_key=GROQ_API_KEY, temperature=temperature)


def get_synthesis_llm(temperature: float = 0.2) -> ChatGroq:
    """Larger model tier — used for answer synthesis, called once per query rather
    than once per chunk."""
    _require_api_key()
    return ChatGroq(model=GROQ_SYNTHESIS_MODEL, api_key=GROQ_API_KEY, temperature=temperature)


def _manual_json_invoke(llm: ChatGroq, pydantic_cls: type[BaseModel], system_prompt: str, user_prompt: str):
    """Fallback path for models/setups where structured/tool-call output does not
    parse cleanly: a strict prompt + manual JSON parse with a retry loop."""
    schema_hint = pydantic_cls.model_json_schema().get("properties", {})
    prompt = (
        f"{system_prompt}\n\nRespond with ONLY a JSON object with these fields: "
        f"{list(schema_hint.keys())}\n\n{user_prompt}\n\nJSON:"
    )
    last_error: Exception | None = None
    for attempt in range(3):
        raw = llm.invoke(prompt).content
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            data = json.loads(raw[start:end])
            return pydantic_cls(**data)
        except Exception as e:  # noqa: BLE001 - retry loop, log and try again
            last_error = e
            logger.warning(
                "%s JSON parse failed (attempt %d): %s", pydantic_cls.__name__, attempt + 1, e
            )
    raise RuntimeError(f"{pydantic_cls.__name__} failed to produce parseable JSON after retries: {last_error}")


def invoke_structured(llm: ChatGroq, pydantic_cls: type[BaseModel], system_prompt: str, user_prompt: str):
    """Try llm.with_structured_output(pydantic_cls); if that fails (some
    models/setups don't parse structured/tool-call output cleanly), fall back to a
    strict prompt + manual JSON parse with a retry loop. Shared by crag/grader.py
    and crag/citation_verify.py so both structured-output call sites behave the
    same way under a flaky model."""
    messages = [("system", system_prompt), ("human", user_prompt)]
    try:
        structured_llm = llm.with_structured_output(pydantic_cls)
        result = structured_llm.invoke(messages)
        return result if isinstance(result, pydantic_cls) else pydantic_cls(**result)
    except Exception as e:  # noqa: BLE001 - structured output unsupported/malformed
        logger.warning(
            "Structured output failed for %s, falling back to manual JSON parse: %s",
            pydantic_cls.__name__,
            e,
        )
        return _manual_json_invoke(llm, pydantic_cls, system_prompt, user_prompt)
