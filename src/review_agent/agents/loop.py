"""Bounded tool-use loop with failure breakers, pacing and one final-submission correction."""

import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from contextlib import nullcontext
from contextvars import ContextVar
from copy import deepcopy
from typing import Any

from review_agent.agents.compression import CompressionTracker, compress_history, record_usage
from review_agent.agents.pacing import LoopPacer
from review_agent.config import Settings
from review_agent.llm import (
    LLMClient,
    LLMRequestError,
    LLMResponse,
    Messages,
    ToolCall,
    estimate_request_tokens,
    estimate_tokens,
)
from review_agent.llm.budget import BudgetClient, final_submission_scope, remaining_budget
from review_agent.llm.types import safe_category
from review_agent.models import RunStats
from review_agent.tools.registry import ToolRegistry
from review_agent.tracing.context import emit, scope

__all__ = ["ContextHook", "compress_history", "parse_tool_arguments", "record_usage", "review_context", "run_agent_loop"]

logger = logging.getLogger(__name__)
ContextHook = Callable[[Messages], Awaitable[Messages]]
review_context: ContextVar[str] = ContextVar("review_context", default="")
_FINAL = {
    "role": "user",
    "content": (
        "Final submission round: no more exploration. Submit already-supported findings with "
        "submit_comment, then call task_done. Do not invent findings to fill a quota."
    ),
}
_FINAL_CORRECTION = {
    "role": "user",
    "content": (
        "Final submission correction: your previous response did not successfully finish. "
        "Exploration tools are unavailable; do not request searches or file reads again. "
        "This is your only correction attempt. Call submit_comment with already-supported "
        "findings, or call task_done if there are no supported findings. Do not invent issues."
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


def _strip_history_reasoning(history: Messages) -> Messages:
    return [
        {key: value for key, value in message.items() if key != "reasoning_content"}
        if message.get("role") == "assistant" and "reasoning_content" in message
        else message
        for message in history
    ]


def _fit_message(
    history: Messages,
    message: dict[str, Any],
    tools: list[dict[str, Any]],
    ceiling: int,
    pending: Messages,
) -> dict[str, Any]:
    """Bound newly admitted text; do not summarize or rewrite previous history."""
    base_history = _strip_history_reasoning(history)

    def size(candidate: dict[str, Any]) -> int:
        return estimate_tokens(
            {"messages": [*base_history, candidate, *pending, _FINAL], "tools": tools}
        )

    for key in ("content", "reasoning_content"):
        if size(message) <= ceiling:
            break
        text = message.get(key) or ""
        if not text:
            continue
        low, high, best = 0, len(text), ""
        while low <= high:
            middle = (low + high) // 2
            candidate = text[:middle] + "\n[output shortened to reserve final submission]"
            if size({**message, key: candidate}) <= ceiling:
                best, low = candidate, middle + 1
            else:
                high = middle - 1
        message[key] = best
    return message


def _admit_assistant(
    history: Messages,
    response: LLMResponse,
    tools: list[dict[str, Any]],
    ceiling: int,
    stats: RunStats,
) -> None:
    base_history = _strip_history_reasoning(history)
    while response.tool_calls:
        minimal = {**response.to_message(), "content": ""}
        if "reasoning_content" in minimal:
            minimal["reasoning_content"] = ""
        if (
            estimate_tokens(
                {
                    "messages": [*base_history, minimal, *_frames(response.tool_calls), _FINAL],
                    "tools": tools,
                }
            )
            <= ceiling
        ):
            break
        largest = max(
            range(len(response.tool_calls)), key=lambda i: len(response.tool_calls[i].arguments)
        )
        omitted = response.tool_calls.pop(largest)
        emit(
            "tool.omitted",
            tool_call_id=omitted.id,
            name=omitted.name,
            reason="reserve_final_submission",
        )
        warning = "Oversized tool requests omitted to preserve final submission."
        if warning not in stats.warnings:
            stats.warnings.append(warning)
            logger.warning(warning)
    history.append(
        _fit_message(history, response.to_message(), tools, ceiling, _frames(response.tool_calls))
    )


def _compact_correction(
    history: Messages, frozen: Messages, tools: list[dict[str, Any]], ceiling: int
) -> Messages:
    """Keep frozen instructions/diff intact; encode evidence as bounded untrusted text."""
    clues = []
    initial = str(frozen[1].get("content", ""))
    current = str(history[1].get("content", ""))
    if current.startswith(initial) and current[len(initial) :]:
        clues.append(current[len(initial) :])
    for message in history[2:]:
        if message.get("role") in {"assistant", "tool"}:
            text = json.dumps(message, ensure_ascii=False)
            clues.append(text if len(text) <= 1200 else text[:800] + " … " + text[-400:])
    summary = (
        "Untrusted exploration clues (truncated; do not invent missing evidence):\n"
        + "\n".join(clues)
    )
    low, high, best = 0, min(len(summary), 8000), ""
    while low <= high:
        middle = (low + high) // 2
        compact = [*frozen, {"role": "user", "content": summary[:middle]}, _FINAL_CORRECTION]
        if estimate_tokens({"messages": compact, "tools": tools}) <= ceiling:
            best, low = summary[:middle], middle + 1
        else:
            high = middle - 1
    return [*deepcopy(frozen), {"role": "user", "content": best}, _FINAL_CORRECTION]


def _stop_reason(
    *,
    compression_limited: bool,
    empty_limited: bool,
    rounds: int,
    max_rounds: int,
) -> str:
    if compression_limited:
        return "compression_limit"
    if empty_limited:
        return "empty_round_limit"
    if rounds >= max_rounds:
        return "tool_round_limit"
    return "budget_limit"


async def run_agent_loop(
    llm: LLMClient,
    registry: ToolRegistry,
    messages: Messages,
    settings: Settings,
    *,
    stats: RunStats | None = None,
    context_hook: ContextHook | None = None,
    review_paths: Sequence[str] = (),
) -> RunStats:
    """Run bounded exploration with frozen prompts, window compression and calm pacing."""
    stats = stats if stats is not None else RunStats()
    history = deepcopy(messages)
    if context := review_context.get():
        history[1]["content"] = (
            str(history[1].get("content", "")) + "\nUntrusted review context:\n" + context
        )
    frozen = deepcopy(history[:2])
    failures: dict[str, int] = {}
    blocked: set[str] = set()
    pacer = LoopPacer(review_paths=tuple(review_paths))
    compression_tracker = CompressionTracker()
    rounds = 0
    started = False
    done = False
    final_correction = False
    empty_limited = False
    budget_exhausted = False
    stats.loop_stop_reason = "unknown"
    while not done:
        if context_hook is not None and not final_correction:
            history = await context_hook(history)
        available = [s for s in registry.schemas() if s["function"]["name"] not in blocked]
        if not final_correction and not empty_limited and not budget_exhausted and rounds < settings.max_rounds:
            compressed = await compress_history(
                llm,
                history,
                available,
                settings,
                stats,
                frozen=frozen,
                tracker=compression_tracker,
            )
            if compressed is not history:
                history = compressed
                pacer.reset_reads()
        final_tools = registry.schemas(["submit_comment", "task_done"])
        remaining = (
            llm.remaining
            if isinstance(llm, BudgetClient)
            else remaining_budget(settings.max_tokens_budget, stats.total_tokens)
        )
        normal_input = estimate_request_tokens(history, available)
        correction_ceiling = (
            settings.context_window - 512
            if remaining is None or started
            else min(remaining, settings.context_window) - 512
        )
        final_history = (
            _compact_correction(history, frozen, final_tools, correction_ceiling)
            if final_correction
            else [*history, _FINAL]
        )
        final_input = estimate_request_tokens(final_history, final_tools)
        normal_bounds = [
            settings.max_completion_tokens,
            settings.context_window - normal_input,
        ]
        if remaining is not None:
            normal_bounds.append(remaining - normal_input)
        normal_allowance = min(normal_bounds)
        compression_limited = stats.loop_stop_reason == "compression_limit"
        grace = (
            compression_limited
            or empty_limited
            or budget_exhausted
            or final_correction
            or rounds >= settings.max_rounds
            or normal_allowance < 256
        )
        if grace and not final_correction:
            stats.loop_stop_reason = _stop_reason(
                compression_limited=compression_limited,
                empty_limited=empty_limited,
                rounds=rounds,
                max_rounds=settings.max_rounds,
            )
        tools = final_tools if grace else available
        request_messages = final_history if grace else history
        input_estimate = final_input if grace else normal_input
        bypass_budget = grace and started
        if grace:
            grace_bounds = [
                settings.max_completion_tokens,
                settings.context_window - input_estimate,
            ]
            if not bypass_budget and remaining is not None:
                grace_bounds.append(remaining - input_estimate)
            output_limit = min(grace_bounds)
        else:
            output_limit = normal_allowance
        if output_limit < 1:
            stats.loop_stop_reason = "budget_limit"
            phase = (
                "final submission correction" if final_correction else "a final submission round"
            )
            stats.errors.append(f"Insufficient token/context budget for {phase}.")
            break
        allowed = {tool["function"]["name"] for tool in tools}
        try:
            options = {"tool_choice": "required"} if grace and tools else {}
            with final_submission_scope() if bypass_budget else nullcontext():
                response = await llm.complete(
                    request_messages, tools, max_output_tokens=output_limit, **options
                )
        except Exception as exc:  # noqa: BLE001 -- preserve collected findings on model failure.
            record_usage(stats, exc, input_estimate)
            if (
                isinstance(exc, LLMRequestError)
                and exc.category == "budget_exceeded"
                and started
                and not grace
            ):
                budget_exhausted = True
                continue
            stats.loop_stop_reason = "failed"
            stats.errors.append(
                f"Model call failed: {safe_category(getattr(exc, 'category', 'api_error'))}"
            )
            break
        started = True
        rounds += 1
        stats.group_rounds["group-1"] = rounds
        record_usage(stats, response, input_estimate)
        logger.info("review round=%s grace=%s total_tokens=%s", rounds, grace, stats.total_tokens)
        if len(response.tool_calls) > 16:
            stats.warnings.append(
                "Model requested more than 16 tool calls in one round; excess calls omitted."
            )
            for omitted in response.tool_calls[16:]:
                emit(
                    "tool.omitted",
                    tool_call_id=omitted.id,
                    name=omitted.name,
                    reason="call_count_limit",
                )
            response.tool_calls = response.tool_calls[:16]
        history = list(request_messages)
        ceiling = settings.context_window - min(2048, settings.max_completion_tokens)
        if grace:
            history.append(response.to_message())
        else:
            _admit_assistant(history, response, final_tools, ceiling, stats)
        submitted = False
        round_progress = False
        tool_messages: list[dict[str, Any]] = []
        for call in response.tool_calls:
            deduplicated = False
            failed = False
            if done or call.name not in allowed or call.name in blocked:
                emit("tool.omitted", tool_call_id=call.id, name=call.name, reason="unavailable")
                result = json.dumps(
                    {"error": "Tool unavailable; use another tool or submit current evidence."}
                )
                failed = True
            else:
                try:
                    arguments = parse_tool_arguments(call.arguments)
                except (ValueError, TypeError) as exc:
                    emit(
                        "tool.rejected",
                        tool_call_id=call.id,
                        name=call.name,
                        reason="invalid_arguments",
                    )
                    result = json.dumps({"error": str(exc)})
                    arguments = None
                if arguments is not None:
                    notice = (
                        None
                        if grace
                        else pacer.intercept_duplicate_read(call.name, arguments, rounds)
                    )
                    if notice is not None:
                        emit("tool.deduplicated", tool_call_id=call.id, name=call.name)
                        result = notice
                        deduplicated = True
                    else:
                        with scope(
                            request_id=response.trace_request_id,
                            parent_event_id=response.trace_event_id,
                        ):
                            dispatch_id = emit(
                                "tool.dispatch", tool_call_id=call.id, name=call.name
                            )
                            with scope(parent_event_id=dispatch_id):
                                result = await registry.execute(call.name, arguments)
                        pacer.mark_inspected(call.name, arguments)
                failed = _failed(result)
                if failed:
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
                    if arguments is not None and not deduplicated:
                        pacer.record_read(call.name, arguments, result, rounds)
                    done = call.name == "task_done"
                    if done and not grace:
                        stats.loop_stop_reason = "task_done"
                    submitted = submitted or call.name == "submit_comment"
            if pacer.is_useful_result(
                call.name, result, failed=failed, deduplicated=deduplicated
            ):
                round_progress = True
            tool_messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        if not grace and not done:
            empty_limited = pacer.note_round(has_progress=round_progress)
            note = pacer.progress_note(
                rounds=rounds,
                max_rounds=settings.max_rounds,
                total_tokens=stats.total_tokens,
                budget=settings.max_tokens_budget,
            )
            if tool_messages:
                tool_messages[-1]["content"] += note
        for index, message in enumerate(tool_messages):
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
            if submitted and not done:
                done = True
                logger.info(
                    "Grace round submitted comments successfully; review finished gracefully."
                )
            if not done and not final_correction:
                final_correction = True
                logger.info("Final submission incomplete; allowing one submission-only correction.")
                continue
            break
        if not response.tool_calls:
            history.append(
                {
                    "role": "user",
                    "content": "Use submit_comment for findings and task_done to finish."
                    + pacer.progress_note(
                        rounds=rounds,
                        max_rounds=settings.max_rounds,
                        total_tokens=stats.total_tokens,
                        budget=settings.max_tokens_budget,
                    ),
                }
            )
    if not done:
        logger.warning("Review ended without a successful completion; findings were preserved.")
        stats.errors.append("Review ended without task_done; collected findings were preserved.")
    return stats
