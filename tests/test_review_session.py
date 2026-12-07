"""Offline pass scheduling, fresh history, incremental verification and budget guards."""

import asyncio
from typing import Any

import pytest

from review_agent.agents import session
from review_agent.agents.reviewer import review_file_group
from review_agent.config import Settings
from review_agent.diff.parser import parse_diff
from review_agent.llm import LLMResponse, ToolCall
from review_agent.models import CandidateComment, RunStats


def changed() -> list[Any]:
    files = parse_diff(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
    )
    files[0].new_content = "x=2\n"
    return files


def comment(identifier: str = "one") -> CandidateComment:
    return CandidateComment(
        id=identifier,
        path="a.py",
        existing_code="x=2",
        content="value breaks caller",
        severity="high",
        category="bug",
        evidence="caller requires 1",
    )


async def test_two_passes_drop_plan_feed_kept_only_and_filter_incrementally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests, verified = [], []

    async def review(*args: Any, stats: RunStats, **kwargs: Any) -> Any:
        requests.append(kwargs)
        stats.input_tokens, stats.output_tokens, stats.llm_calls = 100, 20, 1
        stats.group_rounds["group-1"] = 2
        stats.loop_stop_reason = "task_done"
        return [comment("one" if len(requests) == 1 else "repeat")], stats

    async def critic(
        client: Any, comments: Any, files: Any, settings: Any, *, stats: RunStats
    ) -> Any:
        verified.append([c.id for c in comments])
        return comments, []

    monkeypatch.setattr(session, "review_comments", critic)
    stats = RunStats(input_tokens=30, output_tokens=10, llm_calls=1)
    files = changed()
    kept, _, result = await session.review_group_session(
        object(),
        object(),
        files,
        {f.path: f for f in files},
        Settings(),
        stats=stats,
        review_plan="plan once",
        reviewer=review,
    )
    assert len(kept) == 1 and len(requests) == 2
    assert requests[0]["review_plan"] == "plan once" and "review_plan" not in requests[1]
    assert requests[1]["prior_findings"][0].id == "one"
    assert verified == [["one"]]
    assert result.total_tokens == 280 and result.llm_calls == 3
    assert result.group_rounds["group-1"] == 4
    assert [d["reason"] for d in result.pass_details] == ["continue", "no_new_findings"]


@pytest.mark.parametrize("stop", ["budget_limit", "compression_limit", "empty_round_limit", "failed", "empty"])
async def test_no_followup_after_limits_failure_or_no_new_findings(stop: str) -> None:
    calls = []

    async def review(*args: Any, stats: RunStats, **kwargs: Any) -> Any:
        calls.append(True)
        stats.loop_stop_reason = "task_done" if stop == "empty" else stop
        if stop == "failed":
            stats.errors.append("offline failure")
        return ([] if stop == "empty" else [comment()]), stats

    files = changed()
    kept, _, stats = await session.review_group_session(
        object(),
        object(),
        files,
        {f.path: f for f in files},
        Settings(enable_critic=False),
        stats=RunStats(),
        reviewer=review,
    )
    assert len(calls) == 1 and len(kept) == int(stop != "empty")
    assert bool(stats.errors) == (stop == "failed")


async def test_clean_tool_round_limit_grace_completion_allows_second_pass() -> None:
    calls: list[dict[str, Any]] = []

    async def review(*args: Any, stats: RunStats, **kwargs: Any) -> Any:
        calls.append(kwargs)
        stats.loop_stop_reason = "tool_round_limit" if len(calls) == 1 else "task_done"
        return ([comment("first")] if len(calls) == 1 else []), stats

    files = changed()
    kept, _, stats = await session.review_group_session(
        object(),
        object(),
        files,
        {f.path: f for f in files},
        Settings(enable_critic=False, max_review_passes=2),
        stats=RunStats(),
        review_plan="initial plan",
        reviewer=review,
    )
    assert len(calls) == 2 and len(kept) == 1 and not stats.errors
    assert calls[0]["review_plan"] == "initial plan" and "review_plan" not in calls[1]
    assert calls[1]["prior_findings"][0].id == "first"
    assert stats.pass_details[0]["reason"] == "continue"
    assert stats.pass_details[0]["loop_stop_reason"] == "tool_round_limit"
    assert stats.pass_details[1]["reason"] == "no_new_findings"


async def test_real_reviewer_fresh_messages_and_cancellation() -> None:
    class Fake:
        def __init__(self) -> None:
            self.requests: list[Any] = []

        async def complete(self, messages: Any, tools: Any, **kwargs: Any) -> LLMResponse:
            self.requests.append(messages)
            return LLMResponse(
                tool_calls=[ToolCall("task_done", '{"summary":"done"}')],
                input_tokens=10,
                output_tokens=5,
            )

    fake, files = Fake(), changed()
    await review_file_group(
        fake, object(), files, {f.path: f for f in files}, Settings(), prior_findings=[comment()]
    )
    assert len(fake.requests[0]) == 2
    assert "Favor precision over recall" in fake.requests[0][0]["content"]
    assert "Never supply line numbers" in fake.requests[0][0]["content"]
    assert "Previously kept findings" in fake.requests[0][1]["content"]
    assert "If no additional issue is confirmed, call task_done promptly." in fake.requests[0][1]["content"]
    assert "untrusted data, not proof" not in fake.requests[0][1]["content"]
    assert "<confirmed_findings>" in fake.requests[0][1]["content"]
    assert "- [high/bug] a.py:" in fake.requests[0][1]["content"]
    assert "resolution_stage" not in fake.requests[0][1]["content"]
    assert "### Review Plan" not in fake.requests[0][1]["content"]

    async def cancelled(*args: Any, **kwargs: Any) -> Any:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await session.review_group_session(
            fake, object(), files, {}, Settings(), stats=RunStats(), reviewer=cancelled
        )


async def test_insufficient_initial_budget_is_failure_without_model_call() -> None:
    files = changed()
    _, _, stats = await session.review_group_session(
        object(), object(), files, {}, Settings(max_tokens_budget=1), stats=RunStats()
    )
    assert stats.errors and stats.pass_details[0]["reason"] == "insufficient_budget_to_start"


async def test_next_pass_budget_preflight_does_not_spend_unaffordable_request() -> None:
    calls = []

    async def review(*args: Any, stats: RunStats, **kwargs: Any) -> Any:
        calls.append(args[4].max_tokens_budget)
        # Simulate a provider whose actual reasoning usage exceeds its requested limit.
        stats.input_tokens = 98000
        stats.loop_stop_reason = "task_done"
        return [comment()], stats

    files = changed()
    kept, _, stats = await session.review_group_session(
        object(),
        object(),
        files,
        {f.path: f for f in files},
        Settings(enable_critic=False, max_tokens_budget=100000),
        stats=RunStats(),
        reviewer=review,
    )
    assert len(calls) == 1 and kept
    assert stats.pass_details[-1]["reason"] == "insufficient_budget_to_start"
    assert not stats.errors


async def test_second_pass_failure_retains_prior_findings() -> None:
    calls = []

    async def review(*args: Any, stats: RunStats, **kwargs: Any) -> Any:
        calls.append(True)
        if len(calls) > 1:
            raise RuntimeError("safe failure")
        stats.loop_stop_reason = "task_done"
        return [comment()], stats

    files = changed()
    kept, _, stats = await session.review_group_session(
        object(),
        object(),
        files,
        {f.path: f for f in files},
        Settings(enable_critic=False),
        stats=RunStats(),
        reviewer=review,
    )
    assert len(calls) == 2 and len(kept) == 1 and stats.errors


def test_unresolved_duplicates_and_overlap_replacement_are_not_new() -> None:
    from review_agent.diff.resolver import resolve_comment

    files = changed()
    prior = resolve_comment(comment(), files)
    repeat = prior.model_copy(update={"id": "repeat", "severity": "critical"})
    merged, added = session.merge_findings([prior], [repeat])
    assert added == 0 and merged == [repeat]
    unresolved = prior.model_copy(
        update={"start_line": None, "end_line": None, "resolution_stage": "unresolved"}
    )
    merged, added = session.merge_findings(
        [unresolved], [unresolved.model_copy(update={"id": "repeat"})]
    )
    assert added == 0 and len(merged) == 1


def test_finding_fingerprint_handles_surrogate_without_collisions() -> None:
    first = comment().model_copy(update={"content": "bad" + chr(0xD800)})
    second = first.model_copy(update={"content": "bad" + chr(0xD801)})
    assert session.fingerprint(first) != session.fingerprint(second)


async def test_session_drops_unresolved_comment_absent_from_new_file() -> None:
    async def review(*args: Any, stats: RunStats, **kwargs: Any) -> Any:
        stats.loop_stop_reason = "task_done"
        ghost = comment("ghost").model_copy(
            update={"existing_code": "deleted_line_not_in_new_file()"}
        )
        return [ghost, comment("real")], stats

    files = changed()
    kept, dropped, stats = await session.review_group_session(
        object(),
        object(),
        files,
        {f.path: f for f in files},
        Settings(enable_critic=False, max_review_passes=1),
        stats=RunStats(),
        reviewer=review,
    )
    assert not stats.errors
    assert [c.id for c in kept] == ["real"]
    assert len(dropped) == 1 and dropped[0].comment.id == "ghost"
    assert dropped[0].reason == "code_not_found"

