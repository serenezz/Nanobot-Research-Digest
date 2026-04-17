"""Thin wrapper around the DeepSeek API with the two-tier model strategy.

Two models are used deliberately:
  - FAST model (DeepSeek-V3) for filtering, scoring, and classification tasks.
    Called many times per digest; extremely cheap and fast.
  - STRONG model (DeepSeek-R1) for the final synthesis step where rationale
    quality and deep logic matter most. Called once per digest.

This split is the core cost/quality tradeoff of the system.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
import os
from dotenv import load_dotenv

from openai import OpenAI

FAST_MODEL = "deepseek-chat"
STRONG_MODEL = "deepseek-reasoner"

load_dotenv()

api_key = os.environ.get("DEEPSEEK_API_KEY")


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int


class LLMClient:
    def __init__(self) -> None:
        self._client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )

    def fast(
        self, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.0,
    ) -> LLMResponse:
        """Call the cheap model. Use for filtering, scoring, classification."""
        return self._call(FAST_MODEL, system, user, max_tokens, temperature)

    def strong(
        self, system: str, user: str, max_tokens: int = 4096, temperature: float = 0.0,
    ) -> LLMResponse:
        """Call the strong/reasoning model. Use for final synthesis, grounded rationales."""
        return self._call(STRONG_MODEL, system, user, max_tokens, temperature)

    def fast_json(
        self, system: str, user: str, max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Fast call that expects a JSON response."""
        resp = self.fast(system, user, max_tokens=max_tokens, temperature=0.0)
        return _extract_json(resp.text)

    def _call(
        self, model: str, system: str, user: str, max_tokens: int, temperature: float,
    ) -> LLMResponse:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
        
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        
        text = response.choices[0].message.content or ""
        
        return LLMResponse(
            text=text,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )


def _extract_json(text: str) -> dict[str, Any]:
    """Pull a JSON object out of a model response, tolerating markdown fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [ln for ln in lines if not ln.startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        # Try to find the first { ... } block
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise ValueError(f"Could not parse JSON from LLM response: {e}\n{text}")