"""Core data types for DSR."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


class Role(str, Enum):
    """Supported message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Immutable chat message."""

    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """Unified request for LLM calls."""

    model: str
    messages: tuple[ChatMessage, ...]
    temperature: float = 0.0
    max_tokens: int = 512
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Unified response for LLM calls."""

    text: str
    model: str
    usage_prompt_tokens: int
    usage_completion_tokens: int
