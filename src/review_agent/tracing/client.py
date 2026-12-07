"""Observe logical LLM calls, including injected offline clients."""

import asyncio
import time
from dataclasses import replace
from typing import Any
from uuid import uuid4

from review_agent.llm import LLMClient, LLMResponse, Messages
from review_agent.llm.types import safe_category
from review_agent.tracing.context import emit, scope


class ObservedClient:
    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.max_attempts = getattr(client, "max_attempts", 1)

    async def complete(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
        **options: Any,
    ) -> LLMResponse:
        started = time.monotonic()
        request_id = uuid4().hex
        with scope(request_id=request_id):
            parent = emit(
                "llm.request",
                messages=messages,
                tools=tools,
                max_output_tokens=max_output_tokens,
                options=options,
                model=options.get("model") or getattr(self.client, "model", None),
            )
            with scope(parent_event_id=parent):
                try:
                    result = await self.client.complete(
                        messages, tools, max_output_tokens=max_output_tokens, **options
                    )
                except asyncio.CancelledError:
                    emit("llm.cancelled")
                    raise
                except Exception as exc:
                    emit(
                        "llm.failed",
                        category=safe_category(getattr(exc, "category", "api_error")),
                        attempts=getattr(exc, "attempts", 1),
                        input_tokens=getattr(exc, "input_tokens", 0),
                        output_tokens=getattr(exc, "output_tokens", 0),
                        duration_ms=(time.monotonic() - started) * 1000,
                    )
                    raise
                event_id = emit(
                    "llm.response",
                    content=result.content,
                    tool_calls=[c.to_message() for c in result.tool_calls],
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    attempts=result.attempts,
                    estimated_usage=result.estimated_usage,
                    duration_ms=(time.monotonic() - started) * 1000,
                )
                return replace(result, trace_request_id=request_id, trace_event_id=event_id)
