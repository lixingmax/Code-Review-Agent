"""Single model gateway: routing, bounded retries, budgets and usage accounting."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from review_agent.config import Settings
from review_agent.llm.base import LLMProvider
from review_agent.llm.budget import attempt_allowance, final_submission_bypass
from review_agent.llm.types import (
    LLMRequest,
    LLMRequestError,
    LLMResponse,
    Messages,
    ProviderError,
    Usage,
    estimate_request_tokens,
)
from review_agent.tracing.context import emit


class LLMGateway:
    max_attempts = 3

    def __init__(
        self,
        settings: Settings,
        *,
        provider: LLMProvider,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not settings.llm_model.strip():
            raise ValueError("Set LLM_MODEL before reviewing with a real model.")
        self.model = settings.llm_model.strip()
        self._provider = provider
        self._sleep = sleep
        self._budget = settings.max_tokens_budget
        self.usage = Usage()
        self._lock = asyncio.Lock()
        self._closed = False

    async def complete(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
        model: str | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        selected = self.model if model is None else model.strip()
        if not selected:
            raise ValueError("model must not be blank")
        request = LLMRequest(messages, tools, selected, max_output_tokens, tool_choice)
        # Keep preflight and accounting atomic even if callers share this gateway.
        async with self._lock:
            if self._closed:
                raise LLMRequestError(
                    "Model gateway is closed.", attempts=0, category="gateway_closed"
                )
            return await self._complete(request)

    async def _complete(self, request: LLMRequest) -> LLMResponse:
        estimate = estimate_request_tokens(request.messages, request.tools)
        limit = request.max_output_tokens
        charged_input = charged_output = 0
        attempt = transient_failures = 0
        bypass = final_submission_bypass.get()
        while True:
            over_total = (
                self._budget > 0
                and self.usage.input_tokens + self.usage.output_tokens + estimate + limit
                > self._budget
            )
            over_attempt = (
                attempt_allowance.get() is not None
                and charged_input + charged_output + estimate + limit > attempt_allowance.get()
            )
            if not bypass and (over_total or over_attempt):
                raise LLMRequestError(
                    "Insufficient budget for another model attempt.",
                    attempt,
                    charged_input,
                    charged_output,
                    category="budget_exceeded",
                )
            attempt += 1
            self.usage.llm_calls += 1
            emit("llm.attempt.started", attempt=attempt, model=request.model,
                 max_output_tokens=limit, tool_choice=request.tool_choice)
            try:
                response = await self._provider.invoke(request)
            except (ProviderError, asyncio.CancelledError) as exc:
                # An uncertain request may have completed remotely: charge its full reservation.
                charged_input += estimate
                charged_output += limit
                self.usage.input_tokens += estimate
                self.usage.output_tokens += limit
                emit("llm.attempt.finished", attempt=attempt, status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                     category=getattr(exc, "category", "cancelled"),
                     input_tokens=estimate, output_tokens=limit, estimated_usage=True)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                if (
                    request.tool_choice == "required"
                    and not exc.transient
                    and exc.category == "tool_choice_unsupported"
                ):
                    request = replace(request, tool_choice=None)
                    continue  # At most once; the next request no longer has tool_choice.
                transient_failures += 1
                if not exc.transient or transient_failures >= self.max_attempts:
                    raise LLMRequestError(
                        "Model request failed.",
                        attempt,
                        charged_input,
                        charged_output,
                        category=exc.category,
                    ) from None
                await self._sleep(2 ** (transient_failures - 1))
                continue
            emit("llm.attempt.finished", attempt=attempt, status="success",
                 input_tokens=response.input_tokens or estimate, output_tokens=response.output_tokens or limit,
                 estimated_usage=not response.input_tokens or not response.output_tokens)
            final_input = response.input_tokens or estimate
            final_output = response.output_tokens or limit
            self.usage.input_tokens += final_input
            self.usage.output_tokens += final_output
            return replace(
                response,
                attempts=attempt,
                input_tokens=charged_input + final_input,
                output_tokens=charged_output + final_output,
                estimated_usage=bool(
                    response.estimated_usage
                    or charged_input
                    or not response.input_tokens
                    or not response.output_tokens
                ),
            )

    async def aclose(self) -> None:
        async with self._lock:
            if not self._closed:
                await self._provider.aclose()
                self._closed = True
