"""Async contracts for single-attempt providers and business-facing clients."""

from typing import Any, Protocol

from review_agent.llm.types import LLMRequest, LLMResponse, Messages


class LLMProvider(Protocol):
    async def invoke(self, request: LLMRequest) -> LLMResponse: ...

    async def aclose(self) -> None: ...


class LLMClient(Protocol):
    async def complete(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
        model: str | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse: ...
