"""Thin Google Gemini (google-genai SDK) wrapper with retries and JSON parsing."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from google import genai
from google.genai import types

from src.config import get_gemini_api_key

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Lazy-initialize a single google-genai Client using GEMINI_API_KEY."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=get_gemini_api_key())
    return _client


def _extract_json(text: str) -> Any:
    """Parse JSON from model output, stripping markdown code fences if present."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: locate outermost JSON object/array.
        start_obj = cleaned.find("{")
        start_arr = cleaned.find("[")
        starts = [i for i in (start_obj, start_arr) if i != -1]
        if not starts:
            raise
        start = min(starts)
        opener = cleaned[start]
        closer = "}" if opener == "{" else "]"
        end = cleaned.rfind(closer)
        if end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def generate_json(
    *,
    model: str,
    system_instruction: str,
    prompt: str,
    temperature: float = 0.3,
    max_retries: int = 5,
    thinking_budget: int | None = 0,
    fallback_models: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Call Gemini and parse a JSON object response with retries."""
    client = get_client()
    models_to_try = [model] + [m for m in fallback_models if m != model]
    last_err: Exception | None = None

    for active_model in models_to_try:
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": temperature,
            "response_mime_type": "application/json",
        }
        if thinking_budget is not None and "2.5" in active_model:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=thinking_budget
            )
        config = types.GenerateContentConfig(**config_kwargs)

        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=config,
                )
                text = (response.text or "").strip()
                if not text:
                    raise ValueError("Empty response text from Gemini.")
                parsed = _extract_json(text)
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"Expected JSON object from Gemini, got {type(parsed).__name__}"
                    )
                return parsed
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if "thinking" in msg and "thinking_config" in config_kwargs:
                    config_kwargs.pop("thinking_config", None)
                    config = types.GenerateContentConfig(**config_kwargs)
                    continue
                if attempt < max_retries - 1:
                    # Honor server-suggested retryDelay on 429 rate-limit errors.
                    delay_match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg)
                    if delay_match:
                        sleep_s = float(delay_match.group(1)) + 2.0
                    elif "429" in msg or "resource_exhausted" in msg:
                        sleep_s = min(65.0, 15.0 * (attempt + 1))
                    else:
                        sleep_s = min(15.0, 1.5 * (2**attempt))
                    time.sleep(sleep_s)
    raise RuntimeError(
        f"Gemini JSON call failed across {models_to_try}: {last_err}"
    )
