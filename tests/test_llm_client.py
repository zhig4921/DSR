"""Tests for llm client abstraction."""

import asyncio

from dsr.llm_client import MockLLMClient
from dsr.types import ChatMessage, LLMRequest, Role


def test_mock_llm_client_generate() -> None:
    client = MockLLMClient(response_text="defense-ok", model_name="mock-v1")
    request = LLMRequest(
        model="ignored-by-mock",
        messages=(ChatMessage(role=Role.USER, content="ping"),),
    )

    response = asyncio.run(client.generate(request))

    assert response.text == "defense-ok"
    assert response.model == "mock-v1"
    assert client.last_request == request
    assert response.usage_prompt_tokens == 4
    assert response.usage_completion_tokens == 10
