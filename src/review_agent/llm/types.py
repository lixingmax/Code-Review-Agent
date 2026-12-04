"""Provider-independent request, response and accounting contracts."""

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

Messages = list[dict[str, Any]]


def estimate_tokens(value: Any) -> int:
    """Conservative UTF-8 byte estimate including chat/tool framing overhead."""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8", errors="replace")) + 512


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: str
    id: str = field(default_factory=lambda: "call_" + uuid4().hex)

    def to_message(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1
    estimated_usage: bool = False

    def to_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            message["tool_calls"] = [call.to_message() for call in self.tool_calls]
        return message


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0


@dataclass(frozen=True)
class LLMRequest:
    messages: Messages
    tools: list[dict[str, Any]]
    model: str
    max_output_tokens: int


class LLMRequestError(RuntimeError):
    def __init__(
        self, message: str, attempts: int, input_tokens: int = 0, output_tokens: int = 0
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


class ProviderError(RuntimeError):
    """Sanitized single-attempt failure; only transient errors may be retried."""

    def __init__(self, message: str, *, transient: bool) -> None:
        super().__init__(message)
        self.transient = transient
