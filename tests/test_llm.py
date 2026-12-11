import http.client
import json

import pytest

from app.llm import DEFAULT_MODEL, OPENROUTER_URL, LLMError, OpenRouterClient, client_from_env


class FakeTransport:
    """Records each request and returns a canned (status, body) or raises."""

    def __init__(self, status=200, body=None, raises=None):
        self.status = status
        self.body = body if body is not None else {"choices": [{"message": {"content": " Hello! "}}]}
        self.raises = raises
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append({"url": url, "headers": headers, "body": json.loads(body), "timeout": timeout})
        if self.raises:
            raise self.raises
        raw = self.body if isinstance(self.body, bytes) else json.dumps(self.body).encode()
        return self.status, raw


MESSAGES = [{"role": "user", "content": "hi"}]


def test_complete_returns_stripped_text_and_sends_the_right_request():
    transport = FakeTransport()
    client = OpenRouterClient(api_key="sk-test", model="some/model:free", transport=transport)
    assert client.complete(MESSAGES, max_tokens=50, temperature=0.2) == "Hello!"

    call = transport.calls[0]
    assert call["url"] == OPENROUTER_URL
    assert call["headers"]["Authorization"] == "Bearer sk-test"
    assert call["body"] == {
        "model": "some/model:free",
        "messages": MESSAGES,
        "max_tokens": 50,
        "temperature": 0.2,
        "reasoning": {"effort": "low"},  # keeps reasoning models from using the whole budget
    }
    assert client.requests_made == 1


@pytest.mark.parametrize(
    "status, body, message",
    [
        (401, {"error": {"message": "No auth"}}, "rejected the API key"),
        (402, {"error": {"message": "No credits"}}, "no credits"),
        (429, {"error": {"code": 429, "message": "Rate limit exceeded"}}, "rate limit"),
        (500, {"error": {"message": "Provider down"}}, "HTTP 500: Provider down"),
        (503, b"<html>bad gateway</html>", "HTTP 503"),
        (200, {"error": {"message": "Model unavailable"}}, "Model unavailable"),
        (200, b"not json", "could not read"),
        (200, {"choices": []}, "could not read"),
        (200, {"choices": [{"message": {"content": "   "}}]}, "returned no text"),
        (200, {"model": "x/think:free", "choices": [{"message": {"content": None}}]}, "x/think:free returned no text"),
        (
            200,
            {"model": "x/think:free", "choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
            "x/think:free used its whole token budget thinking",
        ),
    ],
)
def test_errors_become_readable_llm_errors(status, body, message):
    client = OpenRouterClient(api_key="k", transport=FakeTransport(status, body))
    with pytest.raises(LLMError, match=message):
        client.complete(MESSAGES)


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("slow"), ConnectionResetError("reset"), http.client.IncompleteRead(b"partial", 100)],
)
def test_network_failure_is_an_llm_error(failure):
    client = OpenRouterClient(api_key="k", transport=FakeTransport(raises=failure))
    with pytest.raises(LLMError, match="could not reach"):
        client.complete(MESSAGES)
    assert client.requests_made == 1  # failed requests still count


def test_request_cap():
    transport = FakeTransport()
    client = OpenRouterClient(api_key="k", transport=transport, max_requests=2)
    client.complete(MESSAGES)
    client.complete(MESSAGES)
    with pytest.raises(LLMError, match="used its 2 model requests"):
        client.complete(MESSAGES)
    assert len(transport.calls) == 2  # the third was never sent


@pytest.mark.parametrize("environ", [{}, {"OPENROUTER_API_KEY": ""}, {"OPENROUTER_API_KEY": "   "}])
def test_no_key_means_no_client(environ):
    assert client_from_env(environ) is None


def test_client_from_env_defaults_and_override():
    assert client_from_env({"OPENROUTER_API_KEY": "k"}).model == DEFAULT_MODEL
    client = client_from_env({"OPENROUTER_API_KEY": " k ", "OPENROUTER_MODEL": "x/y:free"})
    assert (client.api_key, client.model) == ("k", "x/y:free")
