from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


LIGHTNING_API_URL = "https://lightning.ai/api/v1/chat/completions"

# Dev-only token requested by user for local experimentation.
DEV_AUTH_TOKEN = "6f3df472-15a5-4ea7-96d6-9237eb8c1ca4/aaouam/vision-model"

# Model identifiers
MODEL_GPT_OSS_20B = "lightning-ai/gpt-oss-20b"
MODEL_GEMINI_FLASH = "google/gemini-3-flash-preview"
MODEL_GEMINI_PRO = "google/gemini-3.1-pro-preview"


@dataclass(frozen=True)
class LLMCallMeta:
    model: str
    elapsed_s: float
    prompt_chars: int
    response_chars: int

    def to_record(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "elapsed_s": round(self.elapsed_s, 3),
            "prompt_chars": self.prompt_chars,
            "response_chars": self.response_chars,
        }


class LightningChatClient:
    """HTTP client for Lightning AI chat completions endpoint.

    Supports three models:
    - gpt-oss-20b: cheap/fast, used for triage + bag-of-words
    - gemini-3-flash: medium, alternative for triage + bag-of-words
    - gemini-3.1-pro: smart, used for Python code generation
    """

    def __init__(
        self,
        *,
        api_url: str = LIGHTNING_API_URL,
        auth_token: str = DEV_AUTH_TOKEN,
        timeout_s: int = 120,
    ) -> None:
        self.api_url = api_url
        self.auth_token = auth_token
        self.timeout_s = timeout_s

    def _post(self, model: str, prompt: str) -> Dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.auth_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "reasoning_effort": "high",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
        }

        response = requests.post(
            url=self.api_url,
            headers=headers,
            data=json.dumps(payload),
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        return response.json()

    def chat(self, *, model: str, prompt: str) -> tuple[str, LLMCallMeta]:
        started = time.perf_counter()
        payload = self._post(model, prompt)
        elapsed = time.perf_counter() - started

        choices = payload.get("choices", [])
        if not choices:
            raise RuntimeError(f"No choices in LLM response: {payload}")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, list):
            text_chunks = [
                item.get("text", "") for item in content if isinstance(item, dict)
            ]
            content = "\n".join(text_chunks)
        content = str(content)

        meta = LLMCallMeta(
            model=model,
            elapsed_s=elapsed,
            prompt_chars=len(prompt),
            response_chars=len(content),
        )
        return content, meta

    # ── Convenience wrappers ──────────────────────────────────────────

    def local_chat(self, prompt: str) -> tuple[str, LLMCallMeta]:
        """Call gpt-oss-20b (cheap, fast)."""
        return self.chat(model=MODEL_GPT_OSS_20B, prompt=prompt)

    def flash_chat(self, prompt: str) -> tuple[str, LLMCallMeta]:
        """Call gemini-3-flash (medium quality)."""
        return self.chat(model=MODEL_GEMINI_FLASH, prompt=prompt)

    def pro_chat(self, prompt: str) -> tuple[str, LLMCallMeta]:
        """Call gemini-3.1-pro (high quality, for code generation)."""
        return self.chat(model=MODEL_GEMINI_PRO, prompt=prompt)

    def chat_with_model(self, model_name: str, prompt: str) -> tuple[str, LLMCallMeta]:
        """Call any model by name string."""
        return self.chat(model=model_name, prompt=prompt)
