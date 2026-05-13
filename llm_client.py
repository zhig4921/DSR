"""Unified async LLM client for DSR."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from typing import Any

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

_usage_lock = threading.Lock()
_usage_stats: dict[str, int] = {
    "total_prompt_tokens": 0,
    "total_completion_tokens": 0,
    "total_tokens": 0,
    "call_count": 0,
}
_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    if base_url:
        _client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    else:
        _client = AsyncOpenAI(api_key=api_key)
    return _client


def _update_usage(prompt_tokens: int, completion_tokens: int) -> None:
    total_tokens = prompt_tokens + completion_tokens
    with _usage_lock:
        _usage_stats["total_prompt_tokens"] += prompt_tokens
        _usage_stats["total_completion_tokens"] += completion_tokens
        _usage_stats["total_tokens"] += total_tokens
        _usage_stats["call_count"] += 1


async def call_llm(
    prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> str:
    """Call chat completion API and return plain text output."""
    client = _get_client()
    response = await client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    prompt_tokens = int(getattr(response.usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(response.usage, "completion_tokens", 0) or 0)
    _update_usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)

    message = response.choices[0].message
    content = message.content if message and message.content is not None else ""
    return content


async def call_llm_with_retry(
    prompt: str,
    model: str,
    max_retries: int = 3,
) -> str:
    """Call LLM with retry on failure."""
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return await call_llm(prompt=prompt, model=model, temperature=0.0)
        except Exception as error:  # pragma: no cover - network/API failure path
            last_error = error
            logger.warning("call_llm failed on attempt %s/%s: %s", attempt, max_retries, error)
            if attempt < max_retries:
                await asyncio.sleep(0.5 * attempt)

    if last_error is None:
        raise RuntimeError("call_llm_with_retry failed without explicit error.")
    raise last_error


def _extract_json_block(raw_text: str) -> str:
    text = raw_text.strip()
    if not text:
        return text

    if "```" in text:
        parts = text.split("```")
        for index in range(1, len(parts), 2):
            candidate = parts[index].strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{") or candidate.startswith("["):
                return candidate

    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [value for value in (start_obj, start_arr) if value != -1]
    if starts:
        start = min(starts)
        end_obj = text.rfind("}")
        end_arr = text.rfind("]")
        end = max(end_obj, end_arr)
        if end >= start:
            return text[start : end + 1].strip()

    return text


async def call_json_llm(
    prompt: str,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Call LLM and parse returned JSON, retrying on parse failure."""
    last_error: Exception | None = None
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        raw_text = await call_llm(prompt=prompt, model=model, temperature=0.0)
        try:
            json_text = _extract_json_block(raw_text)
            parsed = json.loads(json_text)
            if not isinstance(parsed, dict):
                raise ValueError("Parsed JSON is not an object.")
            return parsed
        except Exception as error:
            last_error = error
            logger.warning(
                "call_json_llm parse failed on attempt %s/%s: %s",
                attempt,
                max_retries,
                error,
            )
            if attempt < max_retries:
                await asyncio.sleep(0.3 * attempt)

    if last_error is None:
        raise RuntimeError("call_json_llm failed without explicit error.")
    raise ValueError(f"Failed to parse JSON response: {last_error}") from last_error


def get_usage_stats() -> dict[str, int]:
    """Return thread-safe usage statistics snapshot."""
    with _usage_lock:
        return dict(_usage_stats)
