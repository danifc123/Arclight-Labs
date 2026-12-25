"""Minimal chat clients for the supported providers (Ollama and OpenAI)."""

from __future__ import annotations

from typing import Protocol

import httpx

from app.config import Settings

OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class LLMError(Exception):
    """The model could not produce a reply (unreachable, misconfigured or bad response)."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/api/chat"
        self._model = model
        self._timeout = timeout
        self._transport = transport

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self._model,
            "messages": _messages(system, user),
            "stream": False,
            "options": {"temperature": 0},
        }
        body = _post(self._url, payload, {}, self._timeout, self._transport)
        return _content(body, lambda data: data["message"]["content"])


class OpenAIClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout
        self._transport = transport

    def complete(self, system: str, user: str) -> str:
        if not self._api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        payload = {"model": self._model, "messages": _messages(system, user), "temperature": 0}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        body = _post(OPENAI_URL, payload, headers, self._timeout, self._transport)
        return _content(body, lambda data: data["choices"][0]["message"]["content"])


def build_llm_client(settings: Settings) -> LLMClient:
    """Return the client for the configured provider."""
    if settings.llm_provider == "openai":
        return OpenAIClient(
            settings.openai_api_key, settings.openai_model, settings.llm_timeout_seconds
        )
    return OllamaClient(
        settings.ollama_base_url, settings.ollama_model, settings.llm_timeout_seconds
    )


def _content(body: object, pick) -> str:
    try:
        content = pick(body)
    except (KeyError, IndexError, TypeError) as error:
        raise LLMError("Unexpected response from the model provider") from error
    if not isinstance(content, str):
        raise LLMError("The model provider returned no text")
    return content


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _post(
    url: str,
    payload: dict,
    headers: dict,
    timeout: float,
    transport: httpx.BaseTransport | None,
) -> object:
    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            return response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise LLMError("Could not get a reply from the model provider") from error
