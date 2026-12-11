"""A small OpenRouter client using only the standard library.

OpenRouter speaks the OpenAI Chat Completions format, so this stays simple.
The HTTP call is a function passed in (transport), so tests never touch the network.
"""

import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openrouter/free"  # OpenRouter's router that picks a free model per request
DEFAULT_MAX_REQUESTS = 60  # per chat session, so one visitor can't drain the daily free quota
# Reasoning models spend part of max_tokens "thinking" before they write. "low" caps that
# at a small share of the budget so text still fits; models without reasoning ignore it.
REASONING = {"effort": "low"}

# (url, headers, body, timeout_seconds) -> (status_code, response_body)
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


class LLMError(Exception):
    """A model call failed. The message is written to be shown to the person chatting."""


class Completer(Protocol):
    """Anything that turns chat messages into a reply (the real client or a test fake)."""

    requests_made: int

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 300, temperature: float = 0.7) -> str:
        """Return the model's reply text, or raise LLMError."""
        ...


def urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    """POST with urllib. HTTP error statuses are returned, not raised.

    Network failures raise OSError; a connection cut off mid-response raises
    http.client.HTTPException (for example IncompleteRead), which is not an OSError.
    """
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _error_detail(raw: bytes) -> str:
    """OpenRouter's own error message from a response body, if there is one."""
    try:
        message = json.loads(raw)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return ""
    return message if isinstance(message, str) else ""


@dataclass
class OpenRouterClient:
    """Calls OpenRouter's chat completions endpoint and counts the requests it makes."""

    api_key: str
    model: str = DEFAULT_MODEL
    transport: Transport = urllib_transport
    timeout: float = 30.0
    max_requests: int = DEFAULT_MAX_REQUESTS
    requests_made: int = 0

    def complete(self, messages: list[dict[str, str]], max_tokens: int = 300, temperature: float = 0.7) -> str:
        """Send messages and return the reply text. Raises LLMError with a readable message."""
        if self.requests_made >= self.max_requests:
            raise LLMError(
                f"this chat used its {self.max_requests} model requests. Reload the page to start over"
            )
        self.requests_made += 1  # counted before sending: OpenRouter counts failed requests too

        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "reasoning": REASONING,
            }
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-OpenRouter-Title": "floor-control",
        }
        try:
            status, raw = self.transport(OPENROUTER_URL, headers, body, self.timeout)
        except (OSError, http.client.HTTPException) as error:  # no connection, timeout, cut-off response
            raise LLMError("could not reach OpenRouter. Check your internet connection") from error

        if status == 401:
            raise LLMError("OpenRouter rejected the API key. Check OPENROUTER_API_KEY")
        if status == 402:
            raise LLMError("OpenRouter says the account has no credits for this model")
        if status == 429:
            raise LLMError("OpenRouter rate limit reached (free models: 20 a minute, 50 a day without credits)")
        if status != 200:
            detail = _error_detail(raw)
            raise LLMError(f"OpenRouter returned HTTP {status}" + (f": {detail}" if detail else ""))

        try:
            data = json.loads(raw)
            if "error" in data:
                raise LLMError(f"OpenRouter error: {_error_detail(raw) or 'unknown'}")
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise LLMError("OpenRouter sent a reply this app could not read") from error

        if not isinstance(text, str) or not text.strip():
            if choice.get("finish_reason") == "length":
                raise LLMError(
                    f"model {data.get('model', self.model)} used its whole token budget thinking and wrote nothing"
                )
            raise LLMError(f"model {data.get('model', self.model)} returned no text")
        return text.strip()


def client_from_env(environ: dict[str, str] | None = None) -> OpenRouterClient | None:
    """Build a client from OPENROUTER_API_KEY and OPENROUTER_MODEL, or None when no key is set."""
    env = os.environ if environ is None else environ
    key = env.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return None
    model = env.get("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL
    return OpenRouterClient(api_key=key, model=model)
