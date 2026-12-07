"""Shared global token budget (0 = unlimited) with final-submission bypass."""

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


def remaining_budget(budget: int, spent: int) -> int | None:
    """Return remaining tokens when budget > 0, or None when budget == 0 (unlimited)."""
    return None if budget <= 0 else max(0, budget - spent)


@contextmanager
def final_submission_scope() -> Iterator[None]:
    """Allow grace submission, final correction, or Critic past token budget while charging usage."""
    token = final_submission_bypass.set(True)
    try:
        yield
    finally:
        final_submission_bypass.reset(token)


class SharedBudget:
    """Single aggregate token counter shared across all concurrent review groups."""

    def __init__(self, budget: int, *, spent: int = 0) -> None:
        self.budget = max(0, budget)
        self.spent = max(0, spent)

    @property
    def unlimited(self) -> bool:
        return self.budget <= 0

    @property
    def remaining(self) -> int | None:
        return remaining_budget(self.budget, self.spent)

    @property
    def exceeded(self) -> bool:
        return self.budget > 0 and self.spent >= self.budget

    def charge(self, tokens: int) -> None:
        self.spent += max(0, tokens)


class BudgetClient:
    def __init__(self, client: LLMClient, budget: int | SharedBudget) -> None:
        self.client = client
        self.shared = budget if isinstance(budget, SharedBudget) else SharedBudget(budget)
        self.max_attempts = getattr(client, "max_attempts", 1)

    @property
    def budget(self) -> int:
        return self.shared.budget

    @property
    def spent(self) -> int:
        return self.shared.spent

    @spent.setter
    def spent(self, value: int) -> None:
        self.shared.spent = value

    @property
    def remaining(self) -> int | None:
        return self.shared.remaining

    async def complete(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
        **options: Any,
    ) -> LLMResponse:
        remaining = self.shared.remaining
        bypass = final_submission_bypass.get() or remaining is None
        if (
            not bypass
            and remaining is not None
            and estimate_request_tokens(messages, tools) + max_output_tokens > remaining
        ):
            raise LLMRequestError("Stage budget exceeded.", attempts=0, category="budget_exceeded")
        previous = attempt_allowance.get()
        if bypass or remaining is None:
            next_allowance = None
        else:
            next_allowance = min(remaining, previous) if previous is not None else remaining
        token = attempt_allowance.set(next_allowance)
        try:
            response = await self.client.complete(
                messages, tools, max_output_tokens=max_output_tokens, **options
            )
        except Exception as exc:
            self.shared.charge(
                getattr(exc, "input_tokens", 0) + getattr(exc, "output_tokens", 0)
            )
            raise
        else:
            self.shared.charge(
                (response.input_tokens or estimate_request_tokens(messages, tools))
                + (response.output_tokens or estimate_tokens(response.to_message()))
            )
            return response
        finally:
            attempt_allowance.reset(token)
