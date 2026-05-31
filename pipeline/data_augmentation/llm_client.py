from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import requests


def _load_dotenv() -> None:
    """Best-effort .env loader — no dependency on python-dotenv."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not os.environ.get(key):
            os.environ[key] = value


_load_dotenv()

DEFAULT_API_URL = os.environ.get(
    "LLM_API_URL", "https://lightning.ai/api/v1/chat/completions"
)
DEFAULT_AUTH_TOKEN = os.environ.get("LLM_AUTH_TOKEN", "")
DEFAULT_TIMEOUT_S = int(os.environ.get("LLM_TIMEOUT_S", "120"))
DEFAULT_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "high")
DEFAULT_HTTP_MAX_RETRIES = int(os.environ.get("LLM_HTTP_MAX_RETRIES", "5"))
DEFAULT_HTTP_BACKOFF_S = float(os.environ.get("LLM_HTTP_BACKOFF_S", "2.0"))
DEFAULT_HTTP_BACKOFF_CAP_S = float(os.environ.get("LLM_HTTP_BACKOFF_CAP_S", "60.0"))
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}

def _parse_tokens(raw: Union[str, Sequence[str], None]) -> List[str]:
    """Accept a comma-separated string or a sequence and return a clean list."""
    if raw is None:
        return []
    if isinstance(raw, str):
        candidates = raw.split(",")
    else:
        candidates = list(raw)
    return [str(t).strip() for t in candidates if str(t).strip()]


class _TokenPool:
    """Thread-safe pool of auth tokens with per-token cooldown tracking.

    `acquire()` returns an available token, blocking (up to the nearest
    cooldown expiry) if every token is currently rate-limited. `mark_cooldown`
    stamps a token as unusable for N seconds and wakes other waiters so they
    can re-check availability.
    """

    def __init__(self, tokens: Sequence[str]) -> None:
        cleaned = [t for t in tokens if t] or [""]
        self._tokens: List[str] = list(cleaned)
        self._cooldown_until: Dict[str, float] = {t: 0.0 for t in self._tokens}
        self._cond = threading.Condition()

    @property
    def size(self) -> int:
        return len(self._tokens)

    def index_of(self, token: str) -> int:
        try:
            return self._tokens.index(token) + 1
        except ValueError:
            return 0

    def acquire(self) -> str:
        with self._cond:
            while True:
                now = time.monotonic()
                available = [t for t in self._tokens if self._cooldown_until[t] <= now]
                if available:
                    return min(available, key=lambda t: self._cooldown_until[t])
                wait_s = min(self._cooldown_until.values()) - now
                self._cond.wait(timeout=max(wait_s, 0.05))

    def mark_cooldown(self, token: str, seconds: float) -> None:
        with self._cond:
            if token in self._cooldown_until:
                self._cooldown_until[token] = time.monotonic() + max(seconds, 0.0)
                self._cond.notify_all()


MODEL_LOCAL = os.environ.get("LLM_LOCAL_MODEL", "lightning-ai/gpt-oss-20b")
MODEL_CLOUD = os.environ.get("LLM_CLOUD_MODEL", "google/gemini-3-flash-preview")
MODEL_PRO = os.environ.get("LLM_PRO_MODEL", "google/gemini-3.1-pro-preview")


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


class LLMClient:
    """HTTP client for Lightning AI chat completions endpoint.

    Reads configuration from environment variables / .env file:
    - LLM_API_URL
    - LLM_AUTH_TOKEN
    - LLM_TIMEOUT_S
    - LLM_REASONING_EFFORT
    """

    def __init__(
        self,
        *,
        api_url: Optional[str] = None,
        auth_token: Union[str, Sequence[str], None] = None,
        timeout_s: Optional[int] = None,
        max_retries: Optional[int] = None,
        backoff_base_s: Optional[float] = None,
        backoff_cap_s: Optional[float] = None,
    ) -> None:
        self.api_url = api_url or DEFAULT_API_URL
        tokens = _parse_tokens(auth_token) if auth_token is not None else _parse_tokens(DEFAULT_AUTH_TOKEN)
        self.tokens: List[str] = tokens
        self.auth_token: str = tokens[0] if tokens else ""
        self._pool = _TokenPool(tokens if tokens else [""])
        self.timeout_s = timeout_s or DEFAULT_TIMEOUT_S
        self.max_retries = max_retries if max_retries is not None else DEFAULT_HTTP_MAX_RETRIES
        self.backoff_base_s = backoff_base_s if backoff_base_s is not None else DEFAULT_HTTP_BACKOFF_S
        self.backoff_cap_s = backoff_cap_s if backoff_cap_s is not None else DEFAULT_HTTP_BACKOFF_CAP_S

    def _compute_sleep(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.backoff_cap_s)
            except (TypeError, ValueError):
                pass
        return min(self.backoff_base_s * (2 ** attempt), self.backoff_cap_s)

    def _post(self, model: str, prompt: str) -> Dict[str, Any]:
        payload = {
            "model": model,
            "reasoning_effort": DEFAULT_REASONING_EFFORT,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
        }
        body = json.dumps(payload)
        pool_size = self._pool.size
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            token = self._pool.acquire()
            key_tag = f"[key {self._pool.index_of(token)}/{pool_size}]" if pool_size > 1 else ""
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
            try:
                response = requests.post(
                    url=self.api_url,
                    headers=headers,
                    data=body,
                    timeout=self.timeout_s,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                sleep_s = self._compute_sleep(attempt, None)
                print(f"      LLM transport error ({exc.__class__.__name__}) {key_tag}; retry in {sleep_s:.1f}s", flush=True)
                time.sleep(sleep_s)
                continue

            if response.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                sleep_s = self._compute_sleep(attempt, response.headers.get("Retry-After"))
                self._pool.mark_cooldown(token, sleep_s)
                print(f"      LLM HTTP {response.status_code} {key_tag}; cooldown {sleep_s:.1f}s (attempt {attempt + 1}/{self.max_retries})", flush=True)
                continue

            response.raise_for_status()
            return response.json()

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLMClient._post exhausted retries without a response")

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

    def local_chat(self, prompt: str) -> tuple[str, LLMCallMeta]:
        return self.chat(model=MODEL_LOCAL, prompt=prompt)

    def cloud_chat(self, prompt: str) -> tuple[str, LLMCallMeta]:
        return self.chat(model=MODEL_CLOUD, prompt=prompt)

    def pro_chat(self, prompt: str) -> tuple[str, LLMCallMeta]:
        return self.chat(model=MODEL_PRO, prompt=prompt)

    def chat_with_model(self, model_name: str, prompt: str) -> tuple[str, LLMCallMeta]:
        return self.chat(model=model_name, prompt=prompt)
