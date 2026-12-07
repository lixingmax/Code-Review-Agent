"""Task 5 tests use scripted models, mocked SDK calls and disposable Git repositories."""

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, ConfigDict
from typer.testing import CliRunner

from review_agent import cli
from review_agent import pipeline as pipeline_module
from review_agent.agents.loop import parse_tool_arguments, run_agent_loop
from review_agent.config import Settings
from review_agent.llm import (
    LLMGateway,
    LLMRequestError,
    LLMResponse,
    ToolCall,
    estimate_tokens,
)
from review_agent.llm.adapters.openai_compat import OpenAICompatAdapter
from review_agent.models import CandidateComment, ReviewReport
from review_agent.pipeline import review_local
from review_agent.tools.builtin import CommentCollector
from review_agent.tools.registry import ToolRegistry


async def _no_sleep(delay: float) -> None:
    return None


def _gateway(settings: Settings, *, sdk: Any = None, sleep: Any = _no_sleep) -> LLMGateway:
    return LLMGateway(settings, provider=OpenAICompatAdapter(settings, sdk=sdk), sleep=sleep)


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.upper().startswith(("REVIEW_AGENT_", "LLM_")) or key.upper() == "GITHUB_TOKEN":
            monkeypatch.delenv(key)


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(name, json.dumps(arguments))


def _response(*calls: ToolCall, input_tokens: int = 20) -> LLMResponse:
    return LLMResponse(tool_calls=list(calls), input_tokens=input_tokens, output_tokens=10)


def _comment() -> dict[str, str]:
    return {
        "path": "app.py",
        "existing_code": "return value.name",
        "content": "None crashes",
        "severity": "high",
        "category": "bug",
        "evidence": "value may be None",
        "suggestion_code": "return value.name if value is not None else ''",
    }


class FakeLLM:
    def __init__(self, *responses: LLMResponse | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_output_tokens: int,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        self.requests.append(
            deepcopy(
                {
                    "messages": messages,
                    "tools": tools,
                    "limit": max_output_tokens,
                    "tool_choice": tool_choice,
                }
            )
        )
        if not self.responses:
            raise AssertionError("unexpected model request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


async def test_single_aggregate_budget_continues_until_exhausted_then_grace_bypasses() -> None:
    async def run(output: int) -> list[dict[str, Any]]:
        registry, _, _ = _tools()
        first = _response(_call("file_read", path="app.py"), input_tokens=100)
        first.output_tokens = output
        llm = FakeLLM(first, _response(_call("task_done", summary="done")))
        stats = await run_agent_loop(
            llm,
            registry,
            _MESSAGES,
            Settings(max_rounds=6, max_tokens_budget=30000, max_completion_tokens=8192),
        )
        assert not stats.errors
        assert all(request["limit"] <= 8192 for request in llm.requests)
        return llm.requests

    within_budget = await run(12000)
    exhausted = await run(29950)
    assert within_budget[1]["tool_choice"] is None
    assert exhausted[1]["tool_choice"] == "required"
    assert {t["function"]["name"] for t in exhausted[1]["tools"]} == {
        "submit_comment",
        "task_done",
    }


class _Read(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str


class _Submit(BaseModel):
    comments: list[CandidateComment]


class _Done(BaseModel):
    summary: str


def _tools() -> tuple[ToolRegistry, CommentCollector, list[str]]:
    registry, collector, reads = ToolRegistry(), CommentCollector(), []

    def read(args: _Read) -> str:
        reads.append(args.path)
        if args.path == "missing":
            raise FileNotFoundError("offline missing file")
        if args.path == "large":
            return "x" * 65536
        if args.path == "huge_error":
            raise RuntimeError("x" * 70000)
        return "2: return value.name"

    def submit(args: _Submit) -> dict[str, int]:
        collector.comments.extend(args.comments)
        return {"accepted": len(args.comments)}

    def done(args: _Done) -> dict[str, bool]:
        collector.done, collector.summary = True, args.summary
        return {"done": True}

    for name, params, handler in [
        ("file_read", _Read, read),
        ("submit_comment", _Submit, submit),
        ("task_done", _Done, done),
    ]:
        registry.register(name, name, params, handler, builtin=True)
    return registry, collector, reads


_MESSAGES = [{"role": "system", "content": "Review."}, {"role": "user", "content": "Diff."}]


def _token_text(tokens: int) -> str:
    text = "value = item + 123;\n" * tokens
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens(text[:middle]) <= tokens:
            low = middle
        else:
            high = middle - 1
    return text[:low]


async def test_read_submit_done_and_token_accounting() -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(_call("file_read", path="app.py")),
        _response(
            _call("submit_comment", comments=[_comment()]), _call("task_done", summary="done")
        ),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert reads == ["app.py"] and collector.done and len(collector.comments) == 1
    assert stats.total_tokens == 60 and stats.llm_calls == 2 and not stats.errors
    assert _MESSAGES[0]["content"] == "Review."


async def test_grace_and_compact_low_budget_correction_require_tools() -> None:
    registry, collector, reads = _tools()
    first = _response(_call("file_read", path="ok"))
    first.content = _token_text(3500)
    bad = LLMResponse(
        tool_calls=[_call("file_read", path="forbidden")], input_tokens=7000, output_tokens=10
    )
    llm = FakeLLM(first, bad, _response(_call("submit_comment", comments=[_comment()])))
    settings = Settings(max_rounds=1, max_tokens_budget=10000)
    stats = await run_agent_loop(llm, registry, _MESSAGES, settings)
    assert len(llm.requests) == 3 and len(collector.comments) == 1 and reads == ["ok"]
    assert not stats.errors and stats.total_tokens <= 10000
    assert llm.requests[0]["tool_choice"] is None
    assert [r["tool_choice"] for r in llm.requests[1:]] == ["required", "required"]
    correction = llm.requests[-1]
    assert correction["messages"][:2] == _MESSAGES
    assert not any(m["role"] in {"assistant", "tool"} for m in correction["messages"])
    remaining = 10000 - 30 - 7010
    assert (
        estimate_tokens({"messages": correction["messages"], "tools": correction["tools"]})
        + correction["limit"]
        <= remaining
    )
    assert "return value.name" in json.dumps(correction["messages"])
    assert estimate_tokens(llm.requests[1]["messages"]) > estimate_tokens(correction["messages"])


@pytest.mark.parametrize(
    "category", ["timeout", "rate_limit", "budget_exceeded", "connection_error"]
)
async def test_loop_reports_safe_failure_category(category: str) -> None:
    registry, _, _ = _tools()
    llm = FakeLLM(LLMRequestError("sk-secret response body", attempts=1, category=category))
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert f"Model call failed: {category}" in stats.errors
    assert "secret" not in str(stats.errors) and "LLMRequestError" not in str(stats.errors)


@pytest.mark.parametrize("budget,rounds", [(100000, 3), (200000, 6)])
async def test_medium_context_explores_multiple_rounds_before_grace(
    budget: int, rounds: int
) -> None:
    registry, collector, reads = _tools()
    messages = deepcopy(_MESSAGES)
    messages[1]["content"] = _token_text(20000)
    llm = FakeLLM(
        *[_response(_call("file_read", path="app.py"), input_tokens=20000) for _ in range(rounds)],
        _response(_call("submit_comment", comments=[_comment()]), input_tokens=20000),
    )
    llm.max_attempts = 3
    stats = await run_agent_loop(
        llm, registry, messages, Settings(max_rounds=rounds, max_tokens_budget=budget)
    )
    assert len(reads) == rounds and len(collector.comments) == 1 and not stats.errors
    assert all(
        "file_read" in {tool["function"]["name"] for tool in request["tools"]}
        for request in llm.requests[:rounds]
    )
    assert stats.total_tokens <= budget


async def test_grace_submission_without_task_done_is_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry, collector, _ = _tools()
    llm = FakeLLM(
        _response(_call("file_read", path="ok")),
        _response(_call("submit_comment", comments=[_comment()])),
    )
    with caplog.at_level("INFO", logger="review_agent.agents.loop"):
        stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=1))
    assert len(collector.comments) == 1 and not collector.done and not stats.errors
    assert "finished gracefully" in caplog.text
    assert len(llm.requests) == 2  # Successful final submissions need no correction.


@pytest.mark.parametrize("failure", ["unavailable_tool", "invalid_arguments", "text_only"])
async def test_final_submission_gets_one_correction_with_feedback(failure: str) -> None:
    registry, collector, reads = _tools()
    bad = {
        "unavailable_tool": _response(_call("code_search", query="more evidence")),
        "invalid_arguments": _response(ToolCall("submit_comment", '{"comments":"bad"}')),
        "text_only": LLMResponse(
            content="I want to keep looking.", input_tokens=20, output_tokens=10
        ),
    }[failure]
    llm = FakeLLM(
        _response(_call("file_read", path="ok")),
        bad,
        _response(_call("submit_comment", comments=[_comment()])),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=1))
    assert len(llm.requests) == 3 and reads == ["ok"]
    assert len(collector.comments) == 1 and not stats.errors
    assert stats.llm_calls == 3 and stats.input_tokens == 60 and stats.output_tokens == 30
    correction = llm.requests[-1]
    assert "only correction attempt" in correction["messages"][-1]["content"]
    assert {tool["function"]["name"] for tool in correction["tools"]} == {
        "submit_comment",
        "task_done",
    }
    if failure != "text_only":
        assert "error" in json.dumps(correction["messages"])
        assert not any(m["role"] == "tool" for m in correction["messages"])


async def test_final_correction_can_finish_with_no_findings() -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(_call("file_read", path="ok")),
        _response(_call("file_read", path="forbidden")),
        _response(_call("task_done", summary="No supported findings")),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=1))
    assert collector.done and not collector.comments and reads == ["ok"]
    assert len(llm.requests) == 3 and not stats.errors


@pytest.mark.parametrize("again", ["unavailable_tool", "invalid_arguments", "text_only"])
async def test_final_correction_does_not_repeat_or_lose_prior_findings(again: str) -> None:
    registry, collector, reads = _tools()
    last = {
        "unavailable_tool": _response(_call("file_read", path="forbidden-again")),
        "invalid_arguments": _response(ToolCall("task_done", "{}")),
        "text_only": _response(),
    }[again]
    llm = FakeLLM(
        _response(_call("submit_comment", comments=[_comment()])),
        _response(_call("file_read", path="forbidden")),
        last,
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=1))
    assert len(llm.requests) == 3 and len(collector.comments) == 1 and not reads
    assert any("without task_done" in error for error in stats.errors)


async def test_final_correction_model_failure_is_accounted_and_preserves_findings() -> None:
    registry, collector, _ = _tools()
    llm = FakeLLM(
        _response(_call("submit_comment", comments=[_comment()])),
        _response(_call("code_search", query="forbidden")),
        LLMRequestError("offline failure", attempts=2, input_tokens=400, output_tokens=20),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=1))
    assert len(llm.requests) == 3 and len(collector.comments) == 1
    assert stats.llm_calls == 4 and stats.input_tokens == 440 and stats.output_tokens == 40
    assert any("Model call failed" in error for error in stats.errors)


@pytest.mark.parametrize("exhausted", ["tokens", "context"])
async def test_final_correction_cannot_exceed_remaining_budget(exhausted: str) -> None:
    registry, _, reads = _tools()
    bad = LLMResponse(
        content="x" * 40000 if exhausted == "context" else "Not finished",
        input_tokens=9960 if exhausted == "tokens" else 20,
        output_tokens=10,
    )
    llm = FakeLLM(
        _response(_call("file_read", path="ok")),
        bad,
        _response(_call("task_done", summary="done")),
    )
    settings = Settings(
        max_rounds=1,
        max_tokens_budget=10000,
        context_window=3000 if exhausted == "context" else 64000,
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, settings)
    assert len(llm.requests) == (2 if exhausted == "tokens" else 3) and reads == ["ok"]
    assert stats.total_tokens <= settings.max_tokens_budget
    if exhausted == "tokens":
        assert any(
            "Insufficient token/context budget for final submission correction" in error
            for error in stats.errors
        )
    else:
        assert not stats.errors  # Bulky failed response no longer blocks compact recovery.


@pytest.mark.parametrize("normal", [False, True])
async def test_failed_submission_or_non_grace_interrupt_still_reports_error(normal: bool) -> None:
    registry, _, _ = _tools()
    last = (
        RuntimeError("interrupted")
        if normal
        else _response(ToolCall("submit_comment", '{"comments":"bad"}'))
    )
    llm = FakeLLM(_response(_call("file_read", path="ok")), last)
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=6 if normal else 1))
    assert stats.errors and any("without task_done" in error for error in stats.errors)


async def test_three_failures_pause_tool_and_do_not_execute_a_fourth_call() -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(*[_call("file_read", path="missing") for _ in range(4)]),
        _response(_call("file_read", path="missing"), _call("task_done", summary="done")),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert reads == ["missing"] * 3 and collector.done and not stats.errors
    assert {s["function"]["name"] for s in llm.requests[1]["tools"]} == {
        "submit_comment",
        "task_done",
    }
    assert "paused" in json.dumps(llm.requests[1]["messages"])


async def test_success_resets_a_tools_consecutive_failure_count() -> None:
    registry, _, reads = _tools()
    llm = FakeLLM(
        _response(
            _call("file_read", path="missing"),
            _call("file_read", path="ok"),
            _call("file_read", path="missing"),
        ),
        _response(
            _call("file_read", path="missing"),
            _call("file_read", path="ok"),
            _call("task_done", summary="done"),
        ),
    )
    await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert reads == ["missing", "ok", "missing", "missing", "ok"]


@pytest.mark.parametrize("budget_trigger", [False, True])
async def test_grace_round_only_allows_submission(budget_trigger: bool) -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(_call("file_read", path="ok"), input_tokens=49000 if budget_trigger else 20),
        _response(
            _call("file_read", path="forbidden"),
            _call("submit_comment", comments=[_comment()]),
            _call("task_done", summary="done"),
        ),
    )
    settings = Settings(max_rounds=12 if budget_trigger else 1, max_tokens_budget=50000)
    stats = await run_agent_loop(llm, registry, _MESSAGES, settings)
    assert set(reads) <= {"ok"} and collector.done and len(collector.comments) == 1
    assert len(llm.requests) == 2 and stats.total_tokens <= settings.max_tokens_budget
    assert {tool["function"]["name"] for tool in llm.requests[-1]["tools"]} == {
        "submit_comment",
        "task_done",
    }


@pytest.mark.parametrize(
    "raw", ['{"text":"brace } inside"} trailing', '```json\n{"text":"ok"}\n```']
)
def test_json_repair_handles_balanced_objects_and_quoted_braces(raw: str) -> None:
    assert "text" in parse_tool_arguments(raw)


@pytest.mark.parametrize(
    "raw",
    ["[]", "not json", '{"x":', "{broken}"],
)
def test_invalid_arguments_are_rejected(raw: str) -> None:
    with pytest.raises((ValueError, TypeError)):
        parse_tool_arguments(raw)


async def test_bad_arguments_return_feedback_for_model_to_fix() -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(ToolCall("file_read", "{broken}")), _response(_call("task_done", summary="done"))
    )
    await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert not reads and collector.done
    assert "malformed JSON" in json.dumps(llm.requests[1]["messages"])


def test_decoder_recursion_failure_becomes_argument_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def too_deep(*args: Any, **kwargs: Any) -> Any:
        raise RecursionError("deep JSON")

    monkeypatch.setattr(json, "loads", too_deep)
    monkeypatch.setattr(json.JSONDecoder, "raw_decode", too_deep)
    with pytest.raises(ValueError, match="malformed JSON"):
        parse_tool_arguments('{"nested": []}')


async def test_budget_that_cannot_fit_a_request_makes_no_model_call() -> None:
    registry, _, _ = _tools()
    llm = FakeLLM()
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_tokens_budget=1))
    assert not llm.requests and stats.errors and stats.llm_calls == 0


async def test_failure_or_unfinished_final_round_preserves_findings() -> None:
    for last in [RuntimeError("offline failure"), _response()]:
        registry, collector, _ = _tools()
        llm = FakeLLM(
            _response(_call("submit_comment", comments=[_comment()])),
            last,
            RuntimeError("correction failed"),
        )
        stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=1))
        assert len(collector.comments) == 1 and stats.errors
        assert len(llm.requests) == (2 if isinstance(last, RuntimeError) else 3)


def _raw_response(*, usage: bool = True) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_test",
                            function=SimpleNamespace(
                                name="task_done", arguments='{"summary":"done"}'
                            ),
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5) if usage else None,
    )


def _sdk(*results: Any) -> tuple[Any, list[dict[str, Any]]]:
    queued, requests = list(results), []

    async def create(**kwargs: Any) -> Any:
        requests.append(kwargs)
        value = queued.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    ), requests


def _status(code: int) -> APIStatusError:
    response = SimpleNamespace(
        status_code=code,
        headers={},
        request=SimpleNamespace(headers={}),
        history=[],
        next_request=None,
    )
    return APIStatusError("fake secret must not be printed", response=response, body=None)


@pytest.mark.parametrize(
    "error",
    [
        _status(429),
        _status(503),
        APIConnectionError(request=SimpleNamespace(headers={})),
        TimeoutError(),
    ],
)
async def test_client_retries_transient_errors_and_counts_usage(error: Exception) -> None:
    sdk, requests = _sdk(error, error, _raw_response())
    sleeps: list[float] = []

    async def sleep(delay: float) -> None:
        sleeps.append(delay)

    client = _gateway(Settings(llm_model="offline"), sdk=sdk, sleep=sleep)
    response = await client.complete(_MESSAGES, [], max_output_tokens=100)
    assert len(requests) == 3 and sleeps == [1, 2] and response.attempts == 3
    assert client.usage.llm_calls == 3 and response.estimated_usage
    assert client.usage.input_tokens == response.input_tokens > 10
    assert client.usage.output_tokens == response.output_tokens > 5
    assert requests[0]["max_tokens"] == 100 and response.tool_calls[0].name == "task_done"


async def test_client_does_not_retry_auth_errors_or_reveal_error_body() -> None:
    sdk, requests = _sdk(_status(401))
    client = _gateway(Settings(llm_model="offline"), sdk=sdk)
    with pytest.raises(LLMRequestError) as error:
        await client.complete(_MESSAGES, [], max_output_tokens=10)
    assert len(requests) == 1 and "fake secret" not in str(error.value)


async def test_client_retry_exhaustion_and_missing_usage() -> None:
    sdk, requests = _sdk(_status(429), _status(429), _status(429))

    async def sleep(delay: float) -> None:
        return None

    client = _gateway(Settings(llm_model="offline"), sdk=sdk, sleep=sleep)
    with pytest.raises(LLMRequestError) as error:
        await client.complete(_MESSAGES, [], max_output_tokens=10)
    assert len(requests) == 3 and error.value.attempts == 3
    sdk, _ = _sdk(_raw_response(usage=False))
    response = await _gateway(Settings(llm_model="offline"), sdk=sdk).complete(
        _MESSAGES, [], max_output_tokens=100
    )
    assert response.input_tokens > 0 and response.output_tokens > 0


async def test_large_tool_output_cannot_prevent_the_final_round() -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(_call("file_read", path="large")),
        _response(
            _call("submit_comment", comments=[_comment()]), _call("task_done", summary="done")
        ),
    )
    settings = Settings(max_rounds=1)
    stats = await run_agent_loop(llm, registry, _MESSAGES, settings)
    assert reads == ["large"] and collector.done and len(collector.comments) == 1
    assert len(llm.requests) == 2 and not stats.errors
    assert (
        estimate_tokens(
            {"messages": llm.requests[1]["messages"], "tools": llm.requests[1]["tools"]}
        )
        < settings.context_window
    )


async def test_excess_tool_calls_warn_without_failing_successful_finish() -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(*[_call("file_read", path="app.py") for _ in range(17)]),
        _response(_call("task_done", summary="done")),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert len(reads) == 16 and collector.done
    assert len(stats.warnings) == 1 and "16 tool calls" in stats.warnings[0]
    assert not stats.errors


@pytest.mark.parametrize("tool_arguments", [False, True])
async def test_assistant_text_and_tool_arguments_cannot_consume_the_final_round(
    tool_arguments: bool,
) -> None:
    registry, collector, _ = _tools()
    # Isolate context admission; the larger default window also needs a larger budget
    # to fund both exploration and the separately reserved final input.
    settings = Settings(max_rounds=1, max_tokens_budget=400000)
    messages = deepcopy(_MESSAGES)
    overhead = estimate_tokens({"messages": messages, "tools": registry.schemas()})
    messages[1]["content"] = _token_text(settings.context_window - overhead - 4500)
    first = LLMResponse(content=_token_text(10000), input_tokens=20, output_tokens=2500)
    if tool_arguments:
        first = _response(
            _call("submit_comment", comments=[{**_comment(), "existing_code": _token_text(12000)}])
        )
    llm = FakeLLM(first, _response(_call("task_done", summary="done")))
    stats = await run_agent_loop(llm, registry, messages, settings)
    assert len(llm.requests) == 2 and collector.done
    assert not collector.comments
    assert not stats.errors
    assert bool(stats.warnings) == tool_arguments
    assert (
        estimate_tokens(
            {"messages": llm.requests[1]["messages"], "tools": llm.requests[1]["tools"]}
        )
        < settings.context_window
    )


async def test_truncated_error_envelopes_still_trip_the_breaker() -> None:
    registry, collector, reads = _tools()
    llm = FakeLLM(
        _response(*[_call("file_read", path="huge_error") for _ in range(4)]),
        _response(_call("task_done", summary="done")),
    )
    await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert reads == ["huge_error"] * 3 and collector.done
    assert "paused" in json.dumps(llm.requests[-1]["messages"])


async def test_retry_checks_remaining_budget_and_charges_uncertain_attempts() -> None:
    allowance = estimate_tokens({"messages": _MESSAGES, "tools": []}) + 100
    sdk, requests = _sdk(TimeoutError(), _raw_response())

    async def sleep(delay: float) -> None:
        return None

    client = _gateway(
        Settings(llm_model="offline", max_tokens_budget=allowance), sdk=sdk, sleep=sleep
    )
    with pytest.raises(LLMRequestError) as error:
        await client.complete(_MESSAGES, [], max_output_tokens=100)
    assert len(requests) == 1 and error.value.attempts == 1
    assert error.value.input_tokens + error.value.output_tokens == allowance
    assert client.usage.input_tokens + client.usage.output_tokens <= allowance


async def test_failed_model_attempts_reach_report_accounting() -> None:
    registry, _, _ = _tools()
    llm = FakeLLM(LLMRequestError("timeout", attempts=3, input_tokens=1000, output_tokens=200))
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings())
    assert stats.total_tokens == 1200 and stats.llm_calls == 3 and stats.errors


async def test_sdk_retries_are_disabled_and_owned_client_is_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk, _ = _sdk(_raw_response())
    observed: dict[str, Any] = {}

    async def close() -> None:
        observed["closed"] = True

    sdk.close = close

    def factory(**kwargs: Any) -> Any:
        observed.update(kwargs)
        return sdk

    monkeypatch.setattr("review_agent.llm.adapters.openai_compat.AsyncOpenAI", factory)
    client = _gateway(Settings(llm_model="offline", llm_api_key="fake-test-key"))
    await client.complete(_MESSAGES, [], max_output_tokens=100)
    await client.aclose()
    assert observed["max_retries"] == 0 and observed["timeout"] == 120 and observed["closed"]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Offline",
            "-c",
            "user.email=offline@example.invalid",
            *args,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str]:
    _git(tmp_path, "init", "--quiet")
    (tmp_path / "app.py").write_text(
        "def f(value):\n    return value\n", encoding="utf-8", errors="replace"
    )
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "--quiet", "-m", "base")
    base = _git(tmp_path, "show", "--no-patch", "--format=%H", "HEAD")
    (tmp_path / "app.py").write_text(
        "def f(value):\n    return value.name\n", encoding="utf-8", errors="replace"
    )
    return tmp_path, base


async def test_full_pipeline_resolves_and_validates_suggestion_without_writing(
    repo: tuple[Path, str],
) -> None:
    root, base = repo
    source = (root / "app.py").read_bytes()
    llm = FakeLLM(
        _response(_call("file_read", path="app.py", start_line=1, end_line=3)),
        _response(
            _call("submit_comment", comments=[_comment()]), _call("task_done", summary="done")
        ),
    )
    report = await review_local(root, base, settings=Settings(max_review_passes=1), llm=llm)
    assert len(report.comments) == 1 and not report.stats.errors
    assert report.comments[0].start_line == 2 and report.comments[0].suggestion_valid
    assert report.comments[0].suggestion_code.startswith("    return")
    assert (root / "app.py").read_bytes() == source


async def test_sensitive_rename_is_not_rediscovered_through_context_tools(
    repo: tuple[Path, str],
) -> None:
    root, _ = repo
    (root / ".env").write_text("PRIVATE_SENTINEL\n", encoding="utf-8", errors="replace")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "-m", "sensitive base")
    base = _git(root, "show", "--no-patch", "--format=%H", "HEAD")
    (root / ".env").rename(root / "renamed.py")
    (root / "app.py").write_text(
        "def f(value):\n    return value.other\n", encoding="utf-8", errors="replace"
    )
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "-m", "rename")
    llm = FakeLLM(
        _response(_call("file_read", path="renamed.py")),
        _response(_call("task_done", summary="done")),
    )
    report = await review_local(root, base, "HEAD", settings=Settings(), llm=llm)
    assert any(file.reason == "sensitive_path" for file in report.skipped_files)
    assert "PRIVATE_SENTINEL" not in json.dumps(llm.requests)
    assert "sensitive" in json.dumps(llm.requests[-1]["messages"])


async def test_empty_pipeline_does_not_require_credentials(repo: tuple[Path, str]) -> None:
    root, base = repo
    llm = FakeLLM()
    report = await review_local(root, base, base, settings=Settings(), llm=llm)
    assert not report.comments and not llm.requests


@pytest.mark.parametrize("fail", [False, True])
async def test_pipeline_closes_created_gateway_on_success_and_failure(
    repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    closed: list[bool] = []

    class OwnedClient(FakeLLM):
        async def aclose(self) -> None:
            closed.append(True)

    client = OwnedClient(_response(_call("task_done", summary="done")))
    monkeypatch.setattr(pipeline_module, "create_llm_gateway", lambda settings: client)
    if fail:

        async def broken_review(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("offline reviewer failure")

        monkeypatch.setattr(pipeline_module, "review_file_group", broken_review)
        report = await review_local(repo[0], repo[1], settings=Settings())
        assert any("Reviewer pass failed" in error for error in report.stats.errors)
    else:
        report = await review_local(repo[0], repo[1], settings=Settings())
        assert not report.stats.errors
    assert closed == [True]


async def test_recovered_retry_is_a_successful_review_with_an_estimate_warning(
    repo: tuple[Path, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    sdk, _ = _sdk(_status(429), _raw_response())

    async def sleep(delay: float) -> None:
        return None

    settings = Settings(llm_model="offline")
    client = _gateway(settings, sdk=sdk, sleep=sleep)
    report = await review_local(repo[0], repo[1], settings=settings, llm=client)
    assert not report.stats.errors and report.stats.llm_calls == 2
    assert report.stats.total_tokens == client.usage.input_tokens + client.usage.output_tokens
    assert "conservative estimates" in caplog.text


def test_cli_json_output_and_errors(
    repo: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = repo

    async def fake_review(*args: Any, **kwargs: Any) -> ReviewReport:
        return ReviewReport()

    monkeypatch.setattr(cli, "review_local", fake_review)
    output = tmp_path / "reports" / "review.json"
    result = CliRunner().invoke(cli.app, ["local", "--repo", str(root), "--json-out", str(output)])
    assert result.exit_code == 0, result.output
    assert (
        ReviewReport.model_validate_json(output.read_text(encoding="utf-8", errors="replace"))
        == ReviewReport()
    )
    assert CliRunner().invoke(cli.app, ["local", "--max-rounds", "0"]).exit_code != 0



@pytest.mark.parametrize("max_rounds", [1,4])
async def test_reasoning_is_preserved_into_normal_and_grace_requests(max_rounds: int) -> None:
    registry, collector, reads = _tools()
    reasoning = "offline state marker: verify the already-read caller"
    first = _response(_call("file_read",path="app.py"))
    first.reasoning_content = reasoning
    llm = FakeLLM(first,_response(_call("task_done",summary="done")))
    stats = await run_agent_loop(llm,registry,_MESSAGES,Settings(max_rounds=max_rounds))
    assistant = next(m for m in llm.requests[1]["messages"] if m["role"] == "assistant")
    assert assistant["reasoning_content"] == reasoning
    assert assistant["tool_calls"] == [c.to_message() for c in first.tool_calls]
    assert collector.done and reads == ["app.py"] and not stats.errors


async def test_large_reasoning_is_bounded_without_discarding_tool_call() -> None:
    registry, collector, reads = _tools()
    reasoning = _token_text(10000)
    first = _response(_call("file_read",path="app.py"))
    first.reasoning_content = reasoning
    llm = FakeLLM(first,_response(_call("task_done",summary="done")))
    stats = await run_agent_loop(llm,registry,_MESSAGES,Settings(context_window=5000,max_rounds=1))
    assistant = next(m for m in llm.requests[1]["messages"] if m["role"] == "assistant")
    assert assistant["reasoning_content"] and len(assistant["reasoning_content"]) < len(reasoning)
    assert "output shortened" in assistant["reasoning_content"]
    assert first.reasoning_content == reasoning
    assert collector.done and reads == ["app.py"] and not stats.errors and not stats.warnings
    assert estimate_tokens({"messages":llm.requests[1]["messages"],"tools":llm.requests[1]["tools"]}) < 5000


@pytest.mark.parametrize("failed", [False,True])
async def test_compression_accepts_reasoning_history_without_error_log_leak(failed: bool, caplog: pytest.LogCaptureFixture) -> None:
    from review_agent.agents.loop import compress_history
    from review_agent.models import RunStats
    history = deepcopy(_MESSAGES)
    reasoning = "OFFLINE_REASONING_SENTINEL\n" + _token_text(2300)
    for _ in range(4):
        call = _call("file_read",path="app.py")
        history.extend([LLMResponse(tool_calls=[call],reasoning_content=reasoning).to_message(),
                        {"role":"tool","tool_call_id":call.id,"content":"source evidence"}])
    original = deepcopy(history)
    result = TimeoutError("OFFLINE_REASONING_SENTINEL") if failed else LLMResponse(content="paths reviewed; pending caller",input_tokens=10,output_tokens=5)
    llm = FakeLLM(result)
    compact = await compress_history(llm,history,[],Settings(context_window=8000,max_tokens_budget=60000),RunStats())
    summarized = json.loads(llm.requests[0]["messages"][1]["content"])["interactions"]
    assert summarized[0]["reasoning_content"] == reasoning
    assert history == original
    assert compact == history if failed else len(compact) < len(history)
    assert "OFFLINE_REASONING_SENTINEL" not in caplog.text
