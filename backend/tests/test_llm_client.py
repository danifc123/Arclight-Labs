import json

import httpx
import pytest

from app.config import Settings
from app.generation.llm_client import LLMError, OllamaClient, OpenAIClient, build_llm_client


def transport(status: int, body: dict, seen: list | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def test_should_post_chat_without_streaming_when_using_ollama() -> None:
    seen: list[httpx.Request] = []
    client = OllamaClient(
        "http://localhost:11434/", "llama3.1", 5, transport(200, {"message": {"content": "ok"}}, seen)
    )

    reply = client.complete("sys", "usr")

    payload = json.loads(seen[0].content)
    assert reply == "ok"
    assert str(seen[0].url) == "http://localhost:11434/api/chat"
    assert payload["stream"] is False
    assert payload["options"] == {"temperature": 0}
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]


def test_should_send_bearer_key_when_using_openai() -> None:
    seen: list[httpx.Request] = []
    body = {"choices": [{"message": {"content": "ok"}}]}
    client = OpenAIClient("sk-test", "gpt-4o-mini", 5, transport(200, body, seen))

    reply = client.complete("sys", "usr")

    assert reply == "ok"
    assert str(seen[0].url) == "https://api.openai.com/v1/chat/completions"
    assert seen[0].headers["Authorization"] == "Bearer sk-test"


@pytest.mark.parametrize("status,body", [(500, {}), (200, {"unexpected": 1}), (200, {"message": {}})])
def test_should_raise_domain_error_when_provider_response_is_unusable(status, body) -> None:
    client = OllamaClient("http://localhost:11434", "m", 5, transport(status, body))

    with pytest.raises(LLMError):
        client.complete("s", "u")


def test_should_raise_domain_error_when_openai_key_is_missing() -> None:
    client = build_llm_client(Settings(_env_file=None, llm_provider="openai", openai_api_key=""))

    with pytest.raises(LLMError):
        client.complete("s", "u")
