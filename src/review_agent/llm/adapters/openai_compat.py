"""Translate the internal contract to one OpenAI-compatible SDK request."""

from collections.abc import Mapping
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from review_agent.config import Settings
from review_agent.llm.types import LLMRequest, LLMResponse, ProviderError, ToolCall


class OpenAICompatAdapter:
    def __init__(self, settings: Settings, *, sdk: Any | None = None) -> None:
        if sdk is None and settings.llm_api_key is None:
            raise ValueError("Set LLM_API_KEY in .env before reviewing with a real model.")
        self._owned = sdk is None
        self._closed = False
        self._sdk = (
            sdk
            if sdk is not None
            else AsyncOpenAI(
                api_key=settings.llm_api_key.get_secret_value(),
                base_url=str(settings.llm_base_url),
                max_retries=0,
                timeout=settings.llm_timeout_seconds,
            )
        )

    async def invoke(self, request: LLMRequest) -> LLMResponse:
        if self._closed:
            raise ProviderError(
                "Model adapter is closed.", transient=False, category="gateway_closed"
            )
        try:
            options = (
                {"tool_choice": request.tool_choice} if request.tool_choice is not None else {}
            )
            raw = await self._sdk.chat.completions.create(
                model=request.model,
                messages=request.messages,
                tools=request.tools,
                max_tokens=request.max_output_tokens,
                **options,
            )
        except (APIConnectionError, APIStatusError, TimeoutError) as exc:
            transient = isinstance(exc, (APIConnectionError, TimeoutError)) or (
                isinstance(exc, APIStatusError)
                and (exc.status_code == 429 or 500 <= exc.status_code < 600)
            )
            category = "api_error"
            if isinstance(exc, (APITimeoutError, TimeoutError)):
                category = "timeout"
            elif isinstance(exc, APIConnectionError):
                category = "connection_error"
            elif exc.status_code == 429:
                category = "rate_limit"
            elif exc.status_code in {400, 422} and request.tool_choice == "required":
                # Inspect only to classify; never retain or display endpoint response text.
                detail = str(exc.body).lower()
                if "tool_choice" in detail and any(
                    word in detail
                    for word in ("unsupported", "not support", "not allowed", "invalid", "unknown")
                ):
                    category = "tool_choice_unsupported"
            raise ProviderError(
                "Model request failed.", transient=transient, category=category
            ) from None
        except Exception:  # noqa: BLE001 -- never expose SDK bodies or credentials.
            raise ProviderError("Model request failed.", transient=False) from None
        try:
            if not raw.choices:
                raise ProviderError("Model returned no choices.", transient=False)
            message = raw.choices[0].message
            usage = getattr(raw, "usage", None)
            reasoning = getattr(message, "reasoning_content", None)
            if not isinstance(reasoning, str) or not reasoning:
                extra = getattr(message, "model_extra", None)
                reasoning = extra.get("reasoning_content") if isinstance(extra, Mapping) else None
            return LLMResponse(
                content=message.content or "",
                reasoning_content=reasoning if isinstance(reasoning, str) else None,
                finish_reason=getattr(raw.choices[0], "finish_reason", None),
                tool_calls=[
                    ToolCall(call.function.name, call.function.arguments, call.id)
                    for call in (message.tool_calls or [])
                ],
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            )
        except ProviderError:
            raise
        except (AttributeError, TypeError, ValueError):
            raise ProviderError("Model returned an invalid response.", transient=False) from None

    async def aclose(self) -> None:
        if not self._closed:
            if self._owned:
                await self._sdk.close()
            self._closed = True
