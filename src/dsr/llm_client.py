"""Unified LLM client abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod

from dsr.types import LLMRequest, LLMResponse


class BaseLLMClient(ABC):
    """Abstract interface for all LLM providers."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response from a unified request."""


class MockLLMClient(BaseLLMClient):
    """In-memory client for tests and local development."""

    def __init__(self, response_text: str = "ok", model_name: str = "mock-model") -> None:
        self._response_text = response_text
        self._model_name = model_name
        self.last_request: LLMRequest | None = None

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.last_request = request
        return LLMResponse(
            text=self._response_text,
            model=self._model_name,
            usage_prompt_tokens=sum(len(message.content) for message in request.messages),
            usage_completion_tokens=len(self._response_text),
        )
