"""Scoped budget for one stage, including gateway retries; never reset parent usage."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from review_agent.llm.base import LLMClient
from review_agent.llm.types import (
    LLMRequestError,
    LLMResponse,
    Messages,
    estimate_request_tokens,
    estimate_tokens,
)

attempt_allowance: ContextVar[int | None] = ContextVar("attempt_allowance", default=None)
final_submission_bypass: ContextVar[bool] = ContextVar("final_submission_bypass", default=False)


@contextmanager
def final_submission_scope() -> Iterator[None]:
    """Allow one final-submission round past token budget while still charging usage."""
    token = final_submission_bypass.set(True)
    try:
        yield
    finally:
        final_submission_bypass.reset(token)


class BudgetClient:
    def __init__(self, client: LLMClient, budget: int) -> None:
        self.client, self.budget, self.spent = client, max(0, budget), 0
        self.max_attempts = getattr(client, "max_attempts", 1)

    async def complete(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
        **options: Any,
    ) -> LLMResponse:
        remaining = self.budget - self.spent
        bypass = final_submission_bypass.get()
        if (
            not bypass
            and estimate_request_tokens(messages, tools) + max_output_tokens > remaining
        ):
            raise LLMRequestError("Stage budget exceeded.", attempts=0, category="budget_exceeded")
        previous = attempt_allowance.get()
        next_allowance = (
            None
            if bypass
            else (min(remaining, previous) if previous is not None else remaining)
        )
        token = attempt_allowance.set(next_allowance)
        try:
            response = await self.client.complete(
                messages, tools, max_output_tokens=max_output_tokens, **options
            )
        except Exception as exc:
            self.spent += getattr(exc, "input_tokens", 0) + getattr(exc, "output_tokens", 0)
            raise
        else:
            self.spent += (
                response.input_tokens or estimate_request_tokens(messages, tools)
            ) + (response.output_tokens or estimate_tokens(response.to_message()))
            return response
        finally:
            attempt_allowance.reset(token)
