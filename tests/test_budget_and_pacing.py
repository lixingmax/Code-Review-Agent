"""Offline tests for ADR 0006: shared budget, grace bypass, window compression and loop pacing."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, ConfigDict

from review_agent.agents import session
from review_agent.agents.compression import CompressionTracker, compress_history
from review_agent.agents.critic import review_comments
from review_agent.agents.loop import run_agent_loop
from review_agent.agents.planner import plan_groups, plan_review_risks
from review_agent.config import Settings
from review_agent.diff.parser import parse_diff
from review_agent.llm import LLMGateway, LLMRequestError, LLMResponse, ToolCall, estimate_tokens
from review_agent.llm.adapters.openai_compat import OpenAICompatAdapter
from review_agent.llm.budget import BudgetClient
from review_agent.models import CandidateComment, FileDiff, ResolvedComment, ReviewReport, RunStats
from review_agent.tools.builtin import CommentCollector
from review_agent.tools.registry import ToolRegistry
from review_agent.tracing.recorder import read_events
from review_agent.tracing.run import record_run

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


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(name, json.dumps(arguments))


def _comment(path: str = "a.py") -> dict[str, str]:
    return {
        "path": path,
        "existing_code": "return value.name",
        "content": "None crashes",
        "severity": "high",
        "category": "bug",
        "evidence": "value may be None",
    }


class _ReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    start_line: int = 1
    end_line: int = 300
    side: str = "new"


class _SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    path_prefix: str | None = None
    mode: str = "literal"


class _SubmitArgs(BaseModel):
    comments: list[CandidateComment]


class _DoneArgs(BaseModel):
    summary: str


class ScriptedLLM:
    max_attempts = 3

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
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _make_registry(
    *, read_body: str | None = None, search_results: list[list[dict[str, Any]]] | None = None
) -> tuple[ToolRegistry, CommentCollector, list[tuple[str, int, int, str]]]:
    registry, collector = ToolRegistry(), CommentCollector()
    reads: list[tuple[str, int, int, str]] = []
    searches = list(search_results or [])
    body = read_body if read_body is not None else ("line = value.name\n" * 12)

    def read(args: _ReadArgs) -> str:
        reads.append((args.path, args.start_line, args.end_line, args.side))
        return body

    def search(args: _SearchArgs) -> list[dict[str, Any]]:
        return searches.pop(0) if searches else []

    def submit(args: _SubmitArgs) -> dict[str, int]:
        collector.comments.extend(args.comments)
        return {"accepted": len(args.comments)}

    def done(args: _DoneArgs) -> dict[str, bool]:
        collector.done, collector.summary = True, args.summary
        return {"done": True}

    registry.register("file_read", "read", _ReadArgs, read, builtin=True)
    registry.register("code_search", "search", _SearchArgs, search, builtin=True)
    registry.register("submit_comment", "submit", _SubmitArgs, submit, builtin=True)
    registry.register("task_done", "done", _DoneArgs, done, builtin=True)
    return registry, collector, reads


def _raw_sdk_response(call_name: str, arguments: str, prompt_tokens: int, completion_tokens: int) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_grace",
                            function=SimpleNamespace(name=call_name, arguments=arguments),
                        )
                    ],
                ),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


async def test_grace_round_bypasses_exhausted_budget_through_budget_client_and_gateway() -> None:
    responses = [
        _raw_sdk_response("file_read", '{"path":"a.py"}', prompt_tokens=3000, completion_tokens=2000),
        _raw_sdk_response(
            "submit_comment",
            json.dumps({"comments": [_comment("a.py")]}),
            prompt_tokens=600,
            completion_tokens=200,
        ),
    ]

    async def create(**kwargs: Any) -> Any:
        return responses.pop(0)

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    settings = Settings(llm_model="offline", max_tokens_budget=5000, max_completion_tokens=4096)
    gateway = LLMGateway(settings, provider=OpenAICompatAdapter(settings, sdk=sdk))
    budget_client = BudgetClient(gateway, 5000)
    registry, collector, reads = _make_registry()

    stats = await run_agent_loop(budget_client, registry, _MESSAGES, settings)
    assert len(reads) == 1 and len(collector.comments) == 1
    assert not stats.errors
    assert stats.loop_stop_reason == "budget_limit"
    # Grace round bypassed budget_exceeded and still recorded real usage honestly.
    assert stats.total_tokens == 5800
    assert budget_client.spent == 5800
    assert gateway.usage.input_tokens + gateway.usage.output_tokens == 5800


async def test_normal_budget_exceeded_after_start_transitions_to_grace_round() -> None:
    registry, collector, _ = _make_registry()
    llm = ScriptedLLM(
        LLMResponse(tool_calls=[_call("file_read", path="a.py")], input_tokens=100, output_tokens=50),
        LLMRequestError("budget hit on retry", attempts=2, input_tokens=400, output_tokens=100, category="budget_exceeded"),
        LLMResponse(
            tool_calls=[_call("submit_comment", comments=[_comment("a.py")]), _call("task_done", summary="done")],
            input_tokens=120,
            output_tokens=60,
        ),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=5, max_tokens_budget=20000))
    assert not stats.errors and collector.done and len(collector.comments) == 1
    assert stats.loop_stop_reason == "budget_limit"
    assert llm.requests[-1]["tool_choice"] == "required"


async def test_compression_uses_full_completion_limit_and_fails_soft_below_hard_window() -> None:
    history: list[dict[str, Any]] = deepcopy(_MESSAGES)
    for i in range(5):
        call = _call("file_read", path=f"f{i}.py")
        history.extend(
            [
                LLMResponse(content=f"r{i}", tool_calls=[call]).to_message(),
                {"role": "tool", "tool_call_id": call.id, "content": _token_text(1800)},
            ]
        )
    # ~9,500 tokens: between 70% (8,400) and 85% (10,200) of 12,000 -> soft window zone.
    settings = Settings(context_window=12000, max_tokens_budget=80000, max_completion_tokens=8192)
    tracker = CompressionTracker()
    stats = RunStats()
    bad_llm = ScriptedLLM(LLMResponse(content="truncated", finish_reason="length", input_tokens=100, output_tokens=50))
    result = await compress_history(bad_llm, history, [], settings, stats, tracker=tracker)
    assert result == history
    # Not divided by max_attempts=3 and not capped at 2048.
    assert bad_llm.requests[0]["limit"] > 2048
    # Fail-soft: below 85% hard ceiling, do NOT set compression_limit.
    assert stats.loop_stop_reason != "compression_limit"

    # Cooldown suppresses immediate retry until context grows or crosses 85%.
    never_called = ScriptedLLM()
    assert await compress_history(never_called, history, [], settings, stats, tracker=tracker) == history
    assert not never_called.requests

    # Once context crosses 85% hard ceiling, failure DOES set compression_limit.
    hard_settings = Settings(context_window=10500, max_tokens_budget=80000, max_completion_tokens=8192)
    hard_llm = ScriptedLLM(LLMResponse(content="", finish_reason="stop", input_tokens=100, output_tokens=10))
    await compress_history(hard_llm, history, [], hard_settings, stats, tracker=tracker)
    assert stats.loop_stop_reason == "compression_limit"


async def test_calm_progress_stays_silent_early_and_preserves_cache_prefix() -> None:
    registry, collector, _ = _make_registry(search_results=[[{"path": "pkg/a.py", "line": 1, "text": "x"}]])
    llm = ScriptedLLM(
        LLMResponse(
            tool_calls=[
                _call("file_read", path="pkg/a.py", start_line=1, end_line=20),
                _call("code_search", query="x", path_prefix="pkg"),
            ],
            input_tokens=500,
            output_tokens=100,
        ),
        LLMResponse(tool_calls=[_call("file_read", path="pkg/b.py", start_line=1, end_line=20)], input_tokens=600, output_tokens=100),
        LLMResponse(tool_calls=[_call("task_done", summary="done")], input_tokens=700, output_tokens=50),
    )
    settings = Settings(max_rounds=10, max_tokens_budget=10000)
    stats = await run_agent_loop(llm, registry, _MESSAGES, settings)
    assert not stats.errors and collector.done
    # Early rounds must stay completely silent — no "Uninspected review files" nagging.
    round1_tool = llm.requests[1]["messages"][-1]["content"]
    round2_tool = llm.requests[2]["messages"][-1]["content"]
    assert "[Review progress:" not in round1_tool
    assert "[Review progress:" not in round2_tool
    assert "Uninspected review files" not in round1_tool
    # Prompt cache prefix invariant: messages from request[1] are unchanged at the start of request[2].
    assert llm.requests[2]["messages"][: len(llm.requests[1]["messages"])] == llm.requests[1]["messages"]


async def test_duplicate_read_interception_and_reset_after_compression(tmp_path: Path) -> None:
    registry, collector, reads = _make_registry(read_body="def alpha():\n    return 1\n" * 15)
    llm = ScriptedLLM(
        LLMResponse(tool_calls=[_call("file_read", path="a.py", start_line=1, end_line=100)], input_tokens=50, output_tokens=20),
        # Covered sub-range in next round -> intercepted.
        LLMResponse(tool_calls=[_call("file_read", path="a.py", start_line=10, end_line=50)], input_tokens=50, output_tokens=20),
        # Different side -> NOT intercepted.
        LLMResponse(tool_calls=[_call("file_read", path="a.py", start_line=10, end_line=50, side="old")], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("task_done", summary="done")], input_tokens=50, output_tokens=20),
    )
    report = ReviewReport()
    settings = Settings(max_rounds=6, trace_dir=tmp_path)
    with record_run(settings, report):
        stats = await run_agent_loop(llm, registry, _MESSAGES, settings)
    assert not stats.errors and collector.done
    assert reads == [("a.py", 1, 100, "new"), ("a.py", 10, 50, "old")]
    assert "Already read a.py:1-100 (new) in round 1" in llm.requests[2]["messages"][-1]["content"]
    events, _ = read_events(Path(report.stats.trace_path) / "events.jsonl")
    assert any(event.type == "tool.deduplicated" for event in events)


async def test_three_consecutive_empty_searches_stop_and_enter_grace_round() -> None:
    registry, collector, _ = _make_registry(search_results=[[], [], []])
    llm = ScriptedLLM(
        LLMResponse(tool_calls=[_call("code_search", query="nope1")], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("code_search", query="nope2")], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("code_search", query="nope3")], input_tokens=50, output_tokens=20),
        LLMResponse(
            tool_calls=[_call("submit_comment", comments=[_comment("a.py")]), _call("task_done", summary="done")],
            input_tokens=50,
            output_tokens=20,
        ),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=10))
    assert not stats.errors and collector.done and len(collector.comments) == 1
    assert stats.loop_stop_reason == "empty_round_limit"
    assert len(llm.requests) == 4
    # Round 2 includes gentle diagnostic nudge before round 3 stops.
    assert "No new evidence in the last 2 rounds" in llm.requests[2]["messages"][-1]["content"]
    assert llm.requests[3]["tool_choice"] == "required"


async def test_useful_tool_result_resets_empty_round_counter() -> None:
    registry, collector, _ = _make_registry(search_results=[[], [], [], []])
    llm = ScriptedLLM(
        LLMResponse(tool_calls=[_call("code_search", query="miss1")], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("code_search", query="miss2")], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("file_read", path="a.py", start_line=1, end_line=20)], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("code_search", query="miss3")], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("code_search", query="miss4")], input_tokens=50, output_tokens=20),
        LLMResponse(tool_calls=[_call("task_done", summary="done")], input_tokens=50, output_tokens=20),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=10))
    assert not stats.errors and collector.done
    assert stats.loop_stop_reason == "task_done"
    assert len(llm.requests) == 6


async def test_session_gives_pass_one_full_remaining_budget_and_stops_on_empty_round_limit() -> None:
    seen_budgets: list[int] = []

    async def fake_reviewer(*args: Any, stats: RunStats, **kwargs: Any) -> Any:
        seen_budgets.append(args[4].max_tokens_budget)
        stats.loop_stop_reason = "empty_round_limit"
        return [
            CandidateComment(
                id="c1",
                path="a.py",
                existing_code="x=2",
                content="bug",
                severity="high",
                category="bug",
                evidence="ev",
            )
        ], stats

    files = parse_diff("diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n")
    files[0].new_content = "x=2\n"
    stats = RunStats(input_tokens=1000)
    kept, _, result = await session.review_group_session(
        object(),
        object(),
        files,
        {f.path: f for f in files},
        Settings(max_tokens_budget=400000, max_review_passes=2, enable_critic=False),
        stats=stats,
        reviewer=fake_reviewer,
    )
    # No artificial 60%/80% slicing: Pass 1 receives full remaining 399,000 tokens.
    assert seen_budgets == [399000]
    assert len(kept) == 1
    assert result.pass_details[0]["reason"] == "empty_round_limit"


async def test_planner_and_critic_do_not_divide_budget_by_max_attempts() -> None:
    files = parse_diff(
        "".join(
            f"diff --git a/f{i}.py b/f{i}.py\n--- a/f{i}.py\n+++ b/f{i}.py\n@@ -1 +1 @@\n-a=1\n+a=2\n"
            for i in range(4)
        )
    )
    files[0].insertions = 100
    files[0].new_content = "a=2\n"
    llm = ScriptedLLM(
        LLMResponse(content="Summary: check\n1. [high] f0.py", input_tokens=50, output_tokens=20),
        LLMResponse(content="[[0,1,2,3]]", input_tokens=50, output_tokens=10),
        LLMResponse(
            tool_calls=[
                ToolCall(
                    "submit_critic_review",
                    json.dumps(
                        {
                            "analysis": [
                                {
                                    "comment_id": "c1",
                                    "verdict": "keep",
                                    "reasoning": "supported",
                                    "source_evidence": "",
                                }
                            ],
                            "drop_ids": [],
                        }
                    ),
                )
            ],
            input_tokens=50,
            output_tokens=20,
        ),
    )
    # Tight budget (4,000) where dividing by 5*3=15 or 3 would previously squeeze/skip!
    settings = Settings(max_tokens_budget=4000, max_completion_tokens=8192)
    stats = RunStats()
    plan = await plan_review_risks(llm, [files[0]], [], settings, stats)
    assert plan.startswith("Summary:")
    assert llm.requests[0]["limit"] >= 1024
    groups = await plan_groups(llm, files, settings, stats=stats)
    assert len(groups) == 1 and llm.requests[1]["limit"] == 1024
    resolved = ResolvedComment(
        id="c1",
        path="f0.py",
        existing_code="a=2",
        content="issue",
        evidence="ev",
        severity="medium",
        category="bug",
        start_line=1,
        end_line=1,
        resolution_stage="full_file",
    )
    kept, dropped = await review_comments(
        llm, [resolved], [FileDiff(path="f0.py", status="modified", raw_patch="+a=2", new_content="a=2\n")], settings, stats=stats
    )
    assert len(kept) == 1 and not dropped
    assert llm.requests[2]["limit"] >= 1500


async def test_three_text_only_rounds_trigger_empty_round_limit() -> None:
    registry, collector, _ = _make_registry()
    llm = ScriptedLLM(
        LLMResponse(content="thinking 1", input_tokens=30, output_tokens=10),
        LLMResponse(content="thinking 2", input_tokens=30, output_tokens=10),
        LLMResponse(content="thinking 3", input_tokens=30, output_tokens=10),
        LLMResponse(
            tool_calls=[_call("task_done", summary="done")],
            input_tokens=30,
            output_tokens=10,
        ),
    )
    stats = await run_agent_loop(llm, registry, _MESSAGES, Settings(max_rounds=8))
    assert not stats.errors and collector.done
    assert stats.loop_stop_reason == "empty_round_limit"
    assert len(llm.requests) == 4 and llm.requests[3]["tool_choice"] == "required"


async def test_duplicate_read_cache_resets_after_compression() -> None:
    big_body = _token_text(1800)
    registry, collector, reads = _make_registry(read_body=big_body)

    class CompressingLLM:
        def __init__(self) -> None:
            self.step = 0
            self.compressed = False

        async def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            *,
            max_output_tokens: int,
            tool_choice: str | None = None,
        ) -> LLMResponse:
            if not tools:
                self.compressed = True
                return LLMResponse(content="### Identified Code Issues\n(none)", input_tokens=50, output_tokens=20)
            self.step += 1
            if self.step <= 5:
                return LLMResponse(
                    tool_calls=[_call("file_read", path=f"f{self.step}.py", start_line=1, end_line=100)],
                    input_tokens=50,
                    output_tokens=20,
                )
            if self.step == 6:
                # Re-reading f1.py after compression must be allowed (not intercepted).
                return LLMResponse(
                    tool_calls=[_call("file_read", path="f1.py", start_line=1, end_line=100)],
                    input_tokens=50,
                    output_tokens=20,
                )
            return LLMResponse(
                tool_calls=[_call("task_done", summary="done")],
                input_tokens=50,
                output_tokens=20,
            )

    llm = CompressingLLM()
    stats = await run_agent_loop(
        llm,
        registry,
        _MESSAGES,
        Settings(context_window=11000, max_rounds=10, max_tokens_budget=200000),
    )
    assert not stats.errors and collector.done and llm.compressed
    assert [item[0] for item in reads].count("f1.py") == 2


def test_pacer_treats_compact_no_matches_as_empty_search() -> None:
    from review_agent.agents.pacing import LoopPacer

    assert not LoopPacer.is_useful_result(
        "code_search", "No matches found.", failed=False, deduplicated=False
    )
    assert LoopPacer.is_useful_result(
        "code_search", "File: a.py\n1|x = 1", failed=False, deduplicated=False
    )


def test_pacer_stays_quiet_in_early_rounds_and_brakes_near_limits() -> None:
    from review_agent.agents.pacing import LoopPacer, _normalize

    assert _normalize(".gitignore") == ".gitignore"
    assert _normalize("./.github\\workflows\\ci.yml") == ".github/workflows/ci.yml"
    assert _normalize("././src/a.py") == "src/a.py"

    pacer = LoopPacer()
    assert pacer.progress_note(rounds=3, max_rounds=25, total_tokens=40000, budget=400000) == ""
    assert pacer.progress_note(rounds=22, max_rounds=30, total_tokens=0, budget=0) == ""
    late_long = pacer.progress_note(rounds=23, max_rounds=30, total_tokens=0, budget=0)
    assert "7 exploration round(s) left" in late_long and "wrap up" in late_long
    assert "budget used 80%" in pacer.progress_note(
        rounds=5, max_rounds=25, total_tokens=320000, budget=400000
    )


async def test_duplicate_code_search_is_intercepted_and_counts_toward_empty_rounds(
    tmp_path: Path,
) -> None:
    registry, collector, _ = _make_registry(
        search_results=[
            [{"path": "a.py", "line": 1, "text": "def foo():"}],
            [{"path": "b.py", "line": 2, "text": "foo()"}],
        ]
    )
    llm = ScriptedLLM(
        LLMResponse(
            tool_calls=[_call("code_search", query="Foo", path_prefix="./pkg")],
            input_tokens=50,
            output_tokens=20,
        ),
        # Identical normalized case-insensitive literal search -> intercepted!
        LLMResponse(
            tool_calls=[_call("code_search", query="foo", path_prefix="pkg")],
            input_tokens=50,
            output_tokens=20,
        ),
        # Different prefix -> NOT intercepted.
        LLMResponse(
            tool_calls=[_call("code_search", query="foo", path_prefix="other")],
            input_tokens=50,
            output_tokens=20,
        ),
        LLMResponse(
            tool_calls=[_call("task_done", summary="done")],
            input_tokens=50,
            output_tokens=20,
        ),
    )
    report = ReviewReport()
    settings = Settings(max_rounds=8, trace_dir=tmp_path)
    with record_run(settings, report):
        stats = await run_agent_loop(llm, registry, _MESSAGES, settings)
    assert not stats.errors and collector.done
    assert "Already ran identical code_search" in llm.requests[2]["messages"][-1]["content"]
    assert '"duplicate_search": true' in llm.requests[2]["messages"][-1]["content"]
    events, _ = read_events(Path(report.stats.trace_path) / "events.jsonl")
    assert any(
        event.type == "tool.deduplicated" and event.payload.get("name") == "code_search"
        for event in events
    )


async def test_loop_and_budget_client_ignore_historical_reasoning_in_budget_preflight() -> None:
    registry, collector, _ = _make_registry()
    heavy_reasoning = _token_text(3000)
    # Round 1 & 2 accumulate ~6,000 tokens of replay reasoning_content, while actual billable
    # usage stays modest (~2,400 total). With a 6,500 token budget, remaining (~4,100) easily
    # covers round 3 visible prompt + output, so the loop must finish with task_done (not budget_limit).
    scripted = ScriptedLLM(
        LLMResponse(
            tool_calls=[_call("file_read", path="a.py", start_line=1, end_line=20)],
            reasoning_content=heavy_reasoning,
            input_tokens=1000,
            output_tokens=200,
        ),
        LLMResponse(
            tool_calls=[_call("file_read", path="b.py", start_line=1, end_line=20)],
            reasoning_content=heavy_reasoning,
            input_tokens=1000,
            output_tokens=200,
        ),
        LLMResponse(
            tool_calls=[_call("task_done", summary="clean finish")],
            input_tokens=1000,
            output_tokens=100,
        ),
    )
    budget = BudgetClient(scripted, budget=6500)
    settings = Settings(
        max_rounds=5,
        max_tokens_budget=6500,
        context_window=64000,
        max_completion_tokens=1024,
    )
    stats = await run_agent_loop(budget, registry, _MESSAGES, settings)
    assert not stats.errors and collector.done
    assert stats.loop_stop_reason == "task_done"
    # Normal round 3 (not forced into grace/required tool_choice) still replays reasoning_content.
    assert scripted.requests[2]["tool_choice"] is None
    assert any(
        m.get("reasoning_content") == heavy_reasoning for m in scripted.requests[2]["messages"]
    )


async def test_compression_ignores_reasoning_and_keeps_recent_rounds_within_window() -> None:
    # 1. Heavy replay reasoning_content must NOT prematurely trigger 70% window compression.
    history: list[dict[str, Any]] = deepcopy(_MESSAGES)
    for i in range(4):
        call = _call("file_read", path=f"f{i}.py")
        history.extend(
            [
                LLMResponse(tool_calls=[call], reasoning_content=_token_text(3000)).to_message(),
                {"role": "tool", "tool_call_id": call.id, "content": f"short result {i}"},
            ]
        )
    never_called = ScriptedLLM()
    result = await compress_history(
        never_called, history, [], Settings(context_window=12000), RunStats()
    )
    assert result is history and not never_called.requests

    # 2. When visible tool output genuinely exceeds 70%, keep more than 2 rounds if they fit 40%.
    visible_history: list[dict[str, Any]] = deepcopy(_MESSAGES)
    for i in range(8):
        call = _call("file_read", path=f"f{i}.py")
        visible_history.extend(
            [
                LLMResponse(tool_calls=[call]).to_message(),
                {"role": "tool", "tool_call_id": call.id, "content": _token_text(1100)},
            ]
        )
    summarizer = ScriptedLLM(LLMResponse(content="summary of oldest rounds", input_tokens=50, output_tokens=20))
    compact = await compress_history(
        summarizer, visible_history, [], Settings(context_window=12000), RunStats()
    )
    kept_assistants = [m for m in compact[2:] if m.get("role") == "assistant"]
    assert len(kept_assistants) >= 3 and len(compact) < len(visible_history)


async def test_admit_assistant_does_not_drop_task_done_due_to_historical_reasoning() -> None:
    registry, collector, _ = _make_registry()
    heavy = _token_text(3500)
    # Four turns accumulate ~14,000 tokens of replay reasoning_content in an 8,000-token window,
    # while visible prompt stays < 3,000. Round 5 task_done must NOT be omitted as oversized.
    llm = ScriptedLLM(
        *(
            LLMResponse(
                tool_calls=[_call("file_read", path=f"f{i}.py", start_line=1, end_line=10)],
                reasoning_content=heavy,
                input_tokens=500,
                output_tokens=100,
            )
            for i in range(4)
        ),
        LLMResponse(
            tool_calls=[_call("task_done", summary="clean finish")],
            input_tokens=500,
            output_tokens=50,
        ),
    )
    stats = await run_agent_loop(
        llm,
        registry,
        _MESSAGES,
        Settings(context_window=8000, max_rounds=8, max_completion_tokens=1024),
    )
    assert not stats.errors and not stats.warnings and collector.done
    assert stats.loop_stop_reason == "task_done"






