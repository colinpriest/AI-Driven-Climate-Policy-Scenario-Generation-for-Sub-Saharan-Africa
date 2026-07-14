"""OpenAI chat helpers with retry, shared across pipeline stages."""
import json
import re
import time

from openai import OpenAI

import config

_client = OpenAI()

# The gpt-5 reasoning family only accepts the default temperature.
_NO_TEMPERATURE_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def supports_temperature(model: str) -> bool:
    return not model.startswith(_NO_TEMPERATURE_PREFIXES)


def chat(model: str, messages: list[dict], temperature: float | None = 0.0,
         max_retries: int = 5) -> str:
    """Chat completion with exponential-backoff retry."""
    kwargs = {}
    if temperature is not None and supports_temperature(model):
        kwargs["temperature"] = temperature
    for attempt in range(max_retries):
        try:
            response = _client.chat.completions.create(
                model=model, messages=messages, **kwargs)
            return response.choices[0].message.content or ""
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait = min(2 ** attempt * 2, 30)
            print(f"  API error ({exc!r}); retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def chat_json(model: str, messages: list[dict], max_retries: int = 5) -> dict:
    """Chat completion that must return a JSON object."""
    text = chat(model, messages, temperature=None, max_retries=max_retries)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model output: {text[:200]}")
    return json.loads(match.group(0))
