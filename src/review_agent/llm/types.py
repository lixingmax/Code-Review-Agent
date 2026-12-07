"""Provider-independent request, response and accounting contracts."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

Messages = list[dict[str, Any]]
_CATEGORIES = frozenset(
    {
        "budget_exceeded",
        "rate_limit",
        "timeout",
        "connection_error",
        "api_error",
        "gateway_closed",
        "tool_choice_unsupported",
    }
)


def safe_category(category: str) -> str:
    """Only fixed public labels may enter logs; never SDK messages or bodies."""
    return category if category in _CATEGORIES else "api_error"


@lru_cache(maxsize=1)
def _encoding() -> Any:
    """Use an already-loaded or verified cached tokenizer; never download on a cold cache."""
    try:
        import tiktoken
        from tiktoken import registry

        if "cl100k_base" not in registry.ENCODINGS:
            directory = os.environ.get(
                "TIKTOKEN_CACHE_DIR",
                os.environ.get(
                    "DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")
                ),
            )
            if not directory:
                return None
            url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
            cached = Path(directory) / hashlib.sha1(url.encode("utf-8")).hexdigest()
            expected = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
            if hashlib.sha256(cached.read_bytes()).hexdigest() != expected:
                return None
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001 -- offline/missing/corrupt tokenizer must not stop review.
        return None


def estimate_tokens(value: Any) -> int:
    """Count serialized tokens with framing slack, or use an offline byte/3 fallback."""
    text = json.dumps(value, ensure_ascii=False)
    encoding = _encoding()
    if encoding is not None:
        try:
            return len(encoding.encode(text, disallowed_special=())) + 128
        except Exception:  # noqa: BLE001 -- retain the same offline fallback on encode failure.
            return len(text.encode("utf-8", errors="replace")) // 3 + 128
    return len(text.encode("utf-8", errors="replace")) // 3 + 128


def estimate_request_tokens(messages: Messages, tools: list[dict[str, Any]]) -> int:
    """Estimate billable prompt tokens, excluding replay-only assistant reasoning_content."""
    visible = [
        {key: value for key, value in message.items() if key != "reasoning_content"}
        if message.get("role") == "assistant" and "reasoning_content" in message
        else message
        for message in messages
    ]
    return estimate_tokens({"messages": visible, "tools": tools})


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
    finish_reason: str | None = None
    trace_request_id: str | None = None
    trace_event_id: str | None = None
    reasoning_content: str | None = None

    def to_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant"}
        if self.content or not self.tool_calls:
            message["content"] = self.content or None
        if self.reasoning_content:
            message["reasoning_content"] = self.reasoning_content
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
    tool_choice: str | None = None


class LLMRequestError(RuntimeError):
    def __init__(
        self,
        message: str,
        attempts: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
        *,
        category: str = "api_error",
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.input_tokens, self.output_tokens = input_tokens, output_tokens
        self.category = safe_category(category)


class ProviderError(RuntimeError):
    """Sanitized single-attempt failure; only transient errors may be retried."""

    def __init__(self, message: str, *, transient: bool, category: str = "api_error") -> None:
        super().__init__(message)
        self.transient = transient
        self.category = safe_category(category)
