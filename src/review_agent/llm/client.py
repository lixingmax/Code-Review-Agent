"""A small async chat adapter; retries are explicit and SDK retries are disabled."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from review_agent.config import Settings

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


class LLMClient(Protocol):
    async def complete(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
    ) -> LLMResponse: ...


class LLMRequestError(RuntimeError):
    def __init__(
        self, message: str, attempts: int, input_tokens: int = 0, output_tokens: int = 0
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


class OpenAIClient:
    max_attempts = 3

    def __init__(
        self,
        settings: Settings,
        *,
        sdk: Any | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not settings.llm_model.strip():
            raise ValueError("Set LLM_MODEL before reviewing with a real model.")
        if sdk is None and settings.llm_api_key is None:
            raise ValueError("Set LLM_API_KEY in .env before reviewing with a real model.")
        self.model = settings.llm_model.strip()
        self._owned = sdk is None
        self._sdk = (
            sdk
            if sdk is not None
            else AsyncOpenAI(
                api_key=settings.llm_api_key.get_secret_value(),
                base_url=str(settings.llm_base_url),
                max_retries=0,
                timeout=60,
            )
        )
        self._sleep = sleep
        self._budget = settings.max_tokens_budget
        self.usage = Usage()

    async def complete(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
    ) -> LLMResponse:
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        estimate = estimate_tokens({"messages": messages, "tools": tools})
        charged_input = charged_output = 0
        for attempt in range(self.max_attempts):
            if (
                self.usage.input_tokens + self.usage.output_tokens + estimate + max_output_tokens
                > self._budget
            ):
                raise LLMRequestError(
                    "Insufficient budget for another model attempt.",
                    attempt,
                    charged_input,
                    charged_output,
                )
            self.usage.llm_calls += 1
            try:
                raw = await self._sdk.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    max_tokens=max_output_tokens,
                )
            except (APIConnectionError, APIStatusError, TimeoutError) as exc:
                # A timed-out request may have completed remotely; charge its reservation.
                charged_input += estimate
                charged_output += max_output_tokens
                self.usage.input_tokens += estimate
                self.usage.output_tokens += max_output_tokens
                transient = isinstance(exc, (APIConnectionError, TimeoutError)) or (
                    isinstance(exc, APIStatusError)
                    and (exc.status_code == 429 or 500 <= exc.status_code < 600)
                )
                if not transient or attempt == self.max_attempts - 1:
                    raise LLMRequestError(
                        f"Model request failed ({type(exc).__name__}).",
                        attempt + 1,
                        charged_input,
                        charged_output,
                    ) from None
                await self._sleep(2**attempt)
                continue
            if not raw.choices:
                self.usage.input_tokens += estimate
                self.usage.output_tokens += max_output_tokens
                raise LLMRequestError(
                    "Model returned no choices.",
                    attempt + 1,
                    charged_input + estimate,
                    charged_output + max_output_tokens,
                )
            message = raw.choices[0].message
            response = LLMResponse(
                content=message.content or "",
                tool_calls=[
                    ToolCall(call.function.name, call.function.arguments, call.id)
                    for call in (message.tool_calls or [])
                ],
                attempts=attempt + 1,
            )
            usage = getattr(raw, "usage", None)
            final_input = getattr(usage, "prompt_tokens", 0) or estimate
            final_output = getattr(usage, "completion_tokens", 0) or max_output_tokens
            response.estimated_usage = bool(
                charged_input
                or not getattr(usage, "prompt_tokens", 0)
                or not getattr(usage, "completion_tokens", 0)
            )
            response.input_tokens = charged_input + final_input
            response.output_tokens = charged_output + final_output
            self.usage.input_tokens += final_input
            self.usage.output_tokens += final_output
            return response
        raise AssertionError("unreachable retry state")

    async def aclose(self) -> None:
        if self._owned:
            await self._sdk.close()
