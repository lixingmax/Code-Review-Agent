"""Basic tool-use loop with failure breakers, budgets and one submission-only round."""

import json
import logging
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

from review_agent.config import Settings
from review_agent.llm.client import LLMClient, LLMResponse, Messages, ToolCall, estimate_tokens
from review_agent.models import RunStats
from review_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
ContextHook = Callable[[Messages], Awaitable[Messages]]
_FINAL = {
    "role": "user",
    "content": (
        "Final submission round: no more exploration. Submit already-supported findings with "
        "submit_comment, then call task_done. Do not invent findings to fill a quota."
    ),
}


def parse_tool_arguments(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, RecursionError):
        start = raw.find("{")
        if start < 0:
            raise ValueError("tool arguments must contain a JSON object") from None
        try:
            value, _ = json.JSONDecoder().raw_decode(raw[start:])
        except (json.JSONDecodeError, RecursionError):
            raise ValueError("tool arguments contain malformed JSON; correct and retry") from None
    if not isinstance(value, dict):
        raise TypeError("tool arguments must be a JSON object")
    return value


def _failed(text: str) -> bool:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text.lstrip().startswith('{"error":')
    return isinstance(value, dict) and "error" in value


def _frames(calls: list[ToolCall]) -> Messages:
    return [{"role": "tool", "tool_call_id": call.id, "content": ""} for call in calls]


def _fit_message(
    history: Messages,
    message: dict[str, Any],
    tools: list[dict[str, Any]],
    ceiling: int,
    pending: Messages,
) -> dict[str, Any]:
    """Bound newly admitted text; do not summarize or rewrite previous history."""
    text = message.get("content") or ""

    def size(content: str) -> int:
        return estimate_tokens(
            {
                "messages": [*history, {**message, "content": content}, *pending, _FINAL],
                "tools": tools,
            }
        )

    if size(text) > ceiling:
        low, high, best = 0, len(text), ""
        while low <= high:
            middle = (low + high) // 2
            candidate = text[:middle] + "\n[output shortened to reserve final submission]"
            if size(candidate) <= ceiling:
                best, low = candidate, middle + 1
            else:
                high = middle - 1
        message["content"] = best
    return message


def _admit_assistant(
    history: Messages,
    response: LLMResponse,
    tools: list[dict[str, Any]],
    ceiling: int,
    stats: RunStats,
) -> None:
    while response.tool_calls:
        minimal = {**response.to_message(), "content": ""}
        if (
            estimate_tokens(
                {
                    "messages": [*history, minimal, *_frames(response.tool_calls), _FINAL],
                    "tools": tools,
                }
            )
            <= ceiling
        ):
            break
        largest = max(
            range(len(response.tool_calls)), key=lambda i: len(response.tool_calls[i].arguments)
        )
        response.tool_calls.pop(largest)
        if "Oversized tool requests omitted to preserve final submission." not in stats.errors:
            stats.errors.append("Oversized tool requests omitted to preserve final submission.")
    history.append(
        _fit_message(history, response.to_message(), tools, ceiling, _frames(response.tool_calls))
    )


async def run_agent_loop(
    llm: LLMClient,
    registry: ToolRegistry,
    messages: Messages,
    settings: Settings,
    *,
    stats: RunStats | None = None,
    context_hook: ContextHook | None = None,
) -> RunStats:
    """context_hook is reserved for Task 6; no context summarization is done here."""
    stats = stats if stats is not None else RunStats()
    history = deepcopy(messages)
    failures: dict[str, int] = {}
    blocked: set[str] = set()
    rounds = 0
    done = False
    attempts = max(1, int(getattr(llm, "max_attempts", 1)))
    while not done:
        if context_hook is not None:
            history = await context_hook(history)
        available = [s for s in registry.schemas() if s["function"]["name"] not in blocked]
        final_tools = registry.schemas(["submit_comment", "task_done"])
        remaining = settings.max_tokens_budget - stats.total_tokens
        normal_input = estimate_tokens({"messages": history, "tools": available})
        final_history = [*history, _FINAL]
        final_input = estimate_tokens({"messages": final_history, "tools": final_tools})
        reserve = attempts * (final_input + 2048)
        normal_allowance = min(4096, (remaining - reserve) // attempts - normal_input)
        grace = (
            rounds >= settings.max_rounds
            or normal_allowance < 256
            or (normal_input + max(256, normal_allowance) > settings.context_window)
        )
        tools = final_tools if grace else available
        request_messages = final_history if grace else history
        input_estimate = final_input if grace else normal_input
        output_limit = (
            min(
                4096,
                remaining // attempts - input_estimate,
                settings.context_window - input_estimate,
            )
            if grace
            else normal_allowance
        )
        if output_limit < 1:
            stats.errors.append("Insufficient token/context budget for a final submission round.")
            break
        allowed = {tool["function"]["name"] for tool in tools}
        try:
            response = await llm.complete(request_messages, tools, max_output_tokens=output_limit)
        except Exception as exc:  # noqa: BLE001 -- preserve collected findings on model failure.
            stats.llm_calls += getattr(exc, "attempts", 1)
            stats.input_tokens += getattr(exc, "input_tokens", 0)
            stats.output_tokens += getattr(exc, "output_tokens", 0)
            stats.errors.append(f"Model call failed: {type(exc).__name__}")
            break
        rounds += 1
        stats.group_rounds["group-1"] = rounds
        stats.llm_calls += response.attempts
        stats.input_tokens += response.input_tokens or input_estimate
        stats.output_tokens += response.output_tokens or estimate_tokens(response.to_message())
        if response.estimated_usage:
            logger.warning(
                "Token usage includes conservative estimates for failed or unreported requests."
            )
        logger.info("review round=%s grace=%s total_tokens=%s", rounds, grace, stats.total_tokens)
        if len(response.tool_calls) > 16:
            stats.errors.append(
                "Model requested more than 16 tool calls in one round; excess calls omitted."
            )
            response.tool_calls = response.tool_calls[:16]
        history = list(request_messages)
        ceiling = (
            min(
                settings.context_window,
                (settings.max_tokens_budget - stats.total_tokens) // attempts,
            )
            - 2048
        )
        if grace:
            history.append(response.to_message())
        else:
            _admit_assistant(history, response, final_tools, ceiling, stats)
        for index, call in enumerate(response.tool_calls):
            if done or call.name not in allowed or call.name in blocked:
                result = json.dumps(
                    {"error": "Tool unavailable; use another tool or submit current evidence."}
                )
            else:
                try:
                    arguments = parse_tool_arguments(call.arguments)
                    result = await registry.execute(call.name, arguments)
                except (ValueError, TypeError) as exc:
                    result = json.dumps({"error": str(exc)})
                if _failed(result):
                    if len(result) > 2048:
                        result = json.dumps(
                            {
                                "error": "Tool returned an oversized error; correct arguments or change tools."
                            }
                        )
                    failures[call.name] = failures.get(call.name, 0) + 1
                    if failures[call.name] >= 3:
                        blocked.add(call.name)
                        result = json.dumps(
                            {
                                "error": "Tool paused after 3 consecutive failures; change tools or conclude."
                            }
                        )
                else:
                    failures[call.name] = 0
                    done = call.name == "task_done"
            message = {"role": "tool", "tool_call_id": call.id, "content": result}
            history.append(
                message
                if grace
                else _fit_message(
                    history,
                    message,
                    final_tools,
                    ceiling,
                    _frames(response.tool_calls[index + 1 :]),
                )
            )
        if grace:
            break
        if not response.tool_calls:
            history.append(
                {
                    "role": "user",
                    "content": "Use submit_comment for findings and task_done to finish.",
                }
            )
    if not done:
        stats.errors.append("Review ended without task_done; collected findings were preserved.")
    return stats
