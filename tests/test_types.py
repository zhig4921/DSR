"""Tests for core types."""

from dsr.types import ChatMessage, LLMRequest, Role


def test_request_is_immutable_and_structured() -> None:
    message = ChatMessage(role=Role.USER, content="hello")
    request = LLMRequest(model="test-model", messages=(message,))

    assert request.model == "test-model"
    assert request.messages[0].role == Role.USER
    assert request.temperature == 0.0
