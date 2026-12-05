"""Scoped budget for one stage, including gateway retries; never reset parent usage."""

from contextvars import ContextVar
from typing import Any

from review_agent.llm.base import LLMClient
from review_agent.llm.types import LLMRequestError, LLMResponse, Messages, estimate_tokens

attempt_allowance: ContextVar[int | None] = ContextVar("attempt_allowance", default=None)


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
        if estimate_tokens({"messages": messages, "tools": tools}) + max_output_tokens > remaining:
            raise LLMRequestError("Stage budget exceeded.", attempts=0, category="budget_exceeded")
        previous = attempt_allowance.get()
        token = attempt_allowance.set(
            min(remaining, previous) if previous is not None else remaining
        )
        try:
            response = await self.client.complete(
                messages, tools, max_output_tokens=max_output_tokens, **options
            )
        except Exception as exc:
            self.spent += getattr(exc, "input_tokens", 0) + getattr(exc, "output_tokens", 0)
            raise
        else:
            self.spent += (
                response.input_tokens or estimate_tokens({"messages": messages, "tools": tools})
            ) + (response.output_tokens or estimate_tokens(response.to_message()))
            return response
        finally:
            attempt_allowance.reset(token)
