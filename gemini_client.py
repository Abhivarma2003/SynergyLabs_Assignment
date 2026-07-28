"""
Thin wrapper around the Gemini API (uses the current `google-genai` SDK,
not the deprecated `google-generativeai` package). Handles:
- retries with backoff (tenacity)
- forcing JSON-mode output
- token/cost accounting
- malformed-JSON repair (one extra "fix this JSON" call before giving up)
"""
import json
import re
import time
from dataclasses import dataclass

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import config

_client = genai.Client(api_key=config.GEMINI_API_KEY)


@dataclass
class GeminiCallResult:
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cost_usd: float


class TransientAPIError(Exception):
    pass


def _cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens / 1000 * config.PRICE_PER_1K_INPUT
        + completion_tokens / 1000 * config.PRICE_PER_1K_OUTPUT
    )


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=15),
    retry=retry_if_exception_type(TransientAPIError),
    reraise=True,
)
def call_gemini(prompt: str, model_name: str, temperature: float = 0.0) -> GeminiCallResult:
    """Single raw call to Gemini. Raises TransientAPIError on retryable failures."""
    start = time.time()
    try:
        resp = _client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
    except Exception as e:  # noqa: BLE001 - network/API errors treated as retryable
        raise TransientAPIError(str(e)) from e

    latency = time.time() - start
    text = resp.text or ""

    usage = getattr(resp, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
    completion_tokens = getattr(usage, "candidates_token_count", 0) or 0

    return GeminiCallResult(
        raw_text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_s=latency,
        cost_usd=_cost(prompt_tokens, completion_tokens),
    )


def extract_json(text: str) -> dict:
    """Best-effort JSON extraction: strip code fences, find first {...} block."""
    cleaned = re.sub(r"```json|```", "", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def call_gemini_json(
    prompt: str, model_name: str, temperature: float = 0.0, repair_attempts: int = 1
) -> tuple[dict, GeminiCallResult]:
    """
    Calls Gemini expecting JSON back. If parsing fails, asks the model to repair
    its own output (Step 1 requirement: robust malformed-response handling).
    """
    result = call_gemini(prompt, model_name, temperature)
    try:
        parsed = extract_json(result.raw_text)
        return parsed, result
    except (json.JSONDecodeError, AttributeError) as e:
        if repair_attempts <= 0:
            raise ValueError(f"Could not parse judge JSON after repair attempts: {e}") from e
        repair_prompt = (
            "The following text was supposed to be valid JSON but failed to parse. "
            "Return ONLY the corrected, valid JSON object with no commentary and no "
            f"markdown fences.\n\nBROKEN TEXT:\n{result.raw_text}"
        )
        repaired_result = call_gemini(repair_prompt, model_name, temperature=0.0)
        parsed = extract_json(repaired_result.raw_text)
        # combine token accounting from both calls for accurate cost tracking
        repaired_result.prompt_tokens += result.prompt_tokens
        repaired_result.completion_tokens += result.completion_tokens
        repaired_result.cost_usd += result.cost_usd
        repaired_result.latency_s += result.latency_s
        return parsed, repaired_result
