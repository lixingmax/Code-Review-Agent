"""Local event streams are bounded, correlated, private and independent of review."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from review_agent import pipeline
from review_agent.config import Settings
from review_agent.diff.parser import parse_diff
from review_agent.llm import LLMGateway, LLMResponse, ProviderError, ToolCall
from review_agent.llm.budget import BudgetClient
from review_agent.models import ReviewReport
from review_agent.tracing.context import emit, recorder, scope
from review_agent.tracing.recorder import TraceRecorder, read_events
from review_agent.tracing.run import record_run


def test_bounded_snapshots_redaction_and_torn_tail(tmp_path: Path) -> None:
    sink = TraceRecorder(tmp_path, secrets=["my-private-token"], max_bytes=2048)
    value = {"api_key": "other-secret", "text": "my-private-token"}
    sink.emit("snapshot", value)
    value["text"] = "changed"
    sink.emit("large", {"text": "中文" * 10000})
    sink.emit("run.finished", {})
    sink.close()
    path = sink.path / "events.jsonl"
    data = path.read_text(encoding="utf-8", errors="replace")
    assert "other-secret" not in data and "my-private-token" not in data and "changed" not in data
    assert all(len(line.encode("utf-8")) <= 2048 for line in data.splitlines())
    events, complete = read_events(path)
    assert complete and events[1].payload["truncated"]
    with path.open("a", encoding="utf-8", errors="replace") as stream:
        stream.write('{"broken":')
    events, complete = read_events(path)
    assert len(events) == 3 and not complete


async def test_concurrent_event_order_and_scope(tmp_path: Path) -> None:
    sink = TraceRecorder(tmp_path)
    token = recorder.set(sink)

    async def group(number: int) -> None:
        with scope(group_id=f"group-{number}", pass_id=1):
            parent = emit("pass.started")
            await asyncio.sleep(0)
            with scope(parent_event_id=parent):
                emit("pass.finished")

    try:
        await asyncio.gather(*(group(n) for n in range(4)))
    finally:
        recorder.reset(token)
        sink.close()
    events, _ = read_events(sink.path / "events.jsonl")
    assert [e.seq for e in events] == list(range(1, 9))
    assert all(e.group_id and e.pass_id == 1 for e in events)
    parents = {e.event_id for e in events if e.type == "pass.started"}
    assert all(e.parent_event_id in parents for e in events if e.type == "pass.finished")


def test_record_failure_and_disabled_are_explicit(tmp_path: Path) -> None:
    occupied = tmp_path / "file"
    occupied.write_text("occupied", encoding="utf-8", errors="replace")
    report = ReviewReport()
    with record_run(Settings(trace_dir=occupied), report):
        emit("unwritable")
    assert report.stats.trace_status == "failed" and len(report.stats.warnings) == 1
    report = ReviewReport()
    with record_run(Settings(trace_enabled=False), report):
        emit("not_written")
    assert report.stats.trace_status == "disabled" and report.stats.trace_path is None


async def test_full_pipeline_trace_on_off_and_tool_correlation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = parse_diff(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
    )
    files[0].new_content = "x=2\n"
    monkeypatch.setattr(pipeline, "_prepare", lambda *a: (object(), files, files, [], []))
    monkeypatch.setattr(pipeline, "_read_rules", lambda r: "")

    class Fake:
        async def complete(self, messages: Any, tools: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                tool_calls=[ToolCall("task_done", '{"summary":"done"}')],
                input_tokens=10,
                output_tokens=5,
            )

    on = await pipeline.review_local(
        ".", llm=Fake(), settings=Settings(enable_static_scan=False, trace_dir=tmp_path)
    )
    off = await pipeline.review_local(
        ".", llm=Fake(), settings=Settings(enable_static_scan=False, trace_enabled=False)
    )
    assert on.comments == off.comments and on.stats.total_tokens == off.stats.total_tokens == 15
    assert on.stats.trace_status == "complete" and off.stats.trace_status == "disabled"
    events, complete = read_events(Path(on.stats.trace_path) / "events.jsonl")
    assert complete
    kinds = {e.type for e in events}
    assert {
        "run.started",
        "llm.request",
        "llm.response",
        "tool.started",
        "tool.finished",
        "pass.finished",
    } <= kinds
    request = next(e for e in events if e.type == "llm.request")
    tool = next(e for e in events if e.type == "tool.started")
    assert tool.request_id == request.request_id
    assert all(
        e.group_id == "group-1" and e.pass_id == 1 for e in events if e.type.startswith("tool.")
    )
    manifest = json.loads(
        (Path(on.stats.trace_path) / "manifest.json").read_text(encoding="utf-8", errors="replace")
    )
    assert manifest["sample"]["sample_sha256"] and manifest["engine_sha256"]
    files[0].new_content = "x=999\n"
    changed = await pipeline.review_local(
        ".", llm=Fake(), settings=Settings(enable_static_scan=False, trace_dir=tmp_path)
    )
    changed_manifest = json.loads(
        (Path(changed.stats.trace_path) / "manifest.json").read_text(
            encoding="utf-8", errors="replace"
        )
    )
    assert changed_manifest["sample"]["sample_sha256"] != manifest["sample"]["sample_sha256"]


async def test_gateway_attempts_retry_budget_and_cancellation_are_observable(
    tmp_path: Path,
) -> None:
    class Provider:
        def __init__(self) -> None:
            self.calls = 0

        async def invoke(self, request: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                raise ProviderError("safe", transient=True, category="rate_limit")
            return LLMResponse(content="ok", input_tokens=10, output_tokens=5)

        async def aclose(self) -> None:
            pass

    async def sleep(delay: float) -> None:
        pass

    provider = Provider()
    gateway = LLMGateway(Settings(llm_model="fake"), provider=provider, sleep=sleep)
    report = ReviewReport()
    with record_run(Settings(trace_dir=tmp_path), report):
        result = await BudgetClient(gateway, 10000).complete([], [], max_output_tokens=100)
    assert result.attempts == 2
    events, _ = read_events(Path(report.stats.trace_path) / "events.jsonl")
    assert len([e for e in events if e.type == "llm.attempt.started"]) == 2
    provider = Provider()
    gateway = LLMGateway(Settings(llm_model="fake"), provider=provider, sleep=sleep)
    with pytest.raises(RuntimeError):
        await BudgetClient(gateway, 300).complete([], [], max_output_tokens=100)
    assert provider.calls == 1  # A retry cannot borrow the next stage's allocation.


async def test_cancelled_run_has_terminal_marker(tmp_path: Path) -> None:
    report = ReviewReport()
    with pytest.raises(asyncio.CancelledError), record_run(Settings(trace_dir=tmp_path), report):
        raise asyncio.CancelledError()
    events, complete = read_events(Path(report.stats.trace_path) / "events.jsonl")
    assert complete and events[-1].payload["status"] == "cancelled"


def test_stream_write_failure_preserves_readable_prefix(tmp_path: Path) -> None:
    sink = TraceRecorder(tmp_path)
    sink.emit("before", {})
    sink._stream.close()
    sink.emit("after", {})
    sink.emit("ignored", {})
    assert sink.status == "failed" and len(sink.warnings) == 1
    events, complete = read_events(sink.path / "events.jsonl")
    assert len(events) == 1 and not complete


async def test_observed_failure_is_sanitized_and_keeps_request_identity(tmp_path: Path) -> None:
    from review_agent.llm import LLMRequestError
    from review_agent.tracing.client import ObservedClient

    class Fake:
        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            raise LLMRequestError("sensitive-raw-error", attempts=2, category="timeout")

    report = ReviewReport()
    with record_run(Settings(trace_dir=tmp_path), report), pytest.raises(LLMRequestError):
        await ObservedClient(Fake()).complete([], [], max_output_tokens=10)
    path = Path(report.stats.trace_path) / "events.jsonl"
    data = path.read_text(encoding="utf-8", errors="replace")
    assert "sensitive-raw-error" not in data
    events, _ = read_events(path)
    request = next(e for e in events if e.type == "llm.request")
    failed = next(e for e in events if e.type == "llm.failed")
    assert failed.parent_event_id == request.event_id and failed.request_id == request.request_id
    assert failed.payload["category"] == "timeout"


def test_surrogate_tool_text_cannot_abort_recording(tmp_path: Path) -> None:
    sink = TraceRecorder(tmp_path)
    sink.emit("finding.submitted", {"content": "bad" + chr(0xD800), "key" + chr(0xD800): "value"})
    sink.close()
    events, _ = read_events(sink.path / "events.jsonl")
    assert sink.status == "complete" and events[0].payload["content"] == "bad?"


@pytest.mark.parametrize("separator", [chr(0x2028), chr(0x2029), chr(0x85)])
def test_unicode_text_separators_are_not_jsonl_record_boundaries(
    tmp_path: Path, separator: str
) -> None:
    sink = TraceRecorder(tmp_path)
    sink.emit("message", {"text": "a" + separator + "b"})
    sink.emit("run.finished", {})
    sink.close()
    events, complete = read_events(sink.path / "events.jsonl")
    assert complete and len(events) == 2
    assert events[0].payload["text"] == "a" + separator + "b"



async def test_compatibility_fallback_keeps_one_logical_request(tmp_path: Path) -> None:
    from review_agent.tracing.client import ObservedClient
    class Provider:
        async def invoke(self, request: Any) -> LLMResponse:
            if request.tool_choice:
                raise ProviderError("safe",transient=False,category="tool_choice_unsupported")
            return LLMResponse(content="ok",input_tokens=10,output_tokens=5)
        async def aclose(self) -> None: pass
    report = ReviewReport()
    gateway = LLMGateway(Settings(llm_model="fake"),provider=Provider())
    with record_run(Settings(trace_dir=tmp_path),report):
        await ObservedClient(gateway).complete([],[],max_output_tokens=100,tool_choice="required")
    events, _ = read_events(Path(report.stats.trace_path)/"events.jsonl")
    request = next(e for e in events if e.type == "llm.request")
    attempts = [e for e in events if e.type == "llm.attempt.started"]
    assert [e.payload["tool_choice"] for e in attempts] == ["required",None]
    assert all(e.request_id == request.request_id and e.parent_event_id == request.event_id for e in attempts)
