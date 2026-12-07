"""Offline verification, exact overlap boundaries and local CLI end-to-end tests."""

import json
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from review_agent import cli, pipeline
from review_agent.agents.critic import CriticDecision, review_comments
from review_agent.agents.dedup import deduplicate, overlaps
from review_agent.agents.loop import review_context
from review_agent.config import Settings
from review_agent.llm import LLMRequestError, LLMResponse, ToolCall
from review_agent.models import FileDiff, ResolvedComment, RunStats


class FakeLLM:
    def __init__(self, *results: LLMResponse | Exception) -> None:
        self.results = list(results)
        self.requests: list[Any] = []
        self.closed = False

    async def complete(self, messages: Any, tools: Any, *, max_output_tokens: int) -> LLMResponse:
        self.requests.append(
            deepcopy({"messages": messages, "tools": tools, "limit": max_output_tokens})
        )
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def aclose(self) -> None:
        self.closed = True


def comment(
    identifier: str = "one", start: int | None = 22, end: int | None = None, **values: Any
) -> ResolvedComment:
    return ResolvedComment(
        id=identifier,
        path=values.pop("path", "app.py"),
        existing_code="line_22 = 22",
        content=values.pop("content", "An actionable issue"),
        evidence=values.pop("evidence", "Source evidence"),
        severity=values.pop("severity", "medium"),
        category=values.pop("category", "bug"),
        start_line=start,
        end_line=end if end is not None else start,
        resolution_stage="full_file" if start is not None else "unresolved",
        **values,
    )


def source() -> FileDiff:
    return FileDiff(
        path="app.py",
        status="modified",
        raw_patch="@@ -22 +22 @@\n-old\n+line_22 = 22",
        new_content="\n".join(f"line_{i} = {i}" for i in range(1, 81)),
    )


def decision(*items: tuple[str, str, str], tool: bool = True) -> LLMResponse:
    data = {
        "analysis": [
            {
                "comment_id": identifier,
                "verdict": verdict,
                "reasoning": "Source refutes this" if verdict != "keep" else "Evidence supports it",
                "source_evidence": evidence,
            }
            for identifier, verdict, evidence in items
        ],
        "drop_ids": [identifier for identifier, verdict, _ in items if verdict != "keep"],
    }
    text = json.dumps(data)
    return LLMResponse(
        tool_calls=[ToolCall("submit_critic_review", text)] if tool else [],
        content="" if tool else text,
        input_tokens=20,
        output_tokens=10,
    )


@pytest.mark.parametrize("tool", [True, False])
async def test_critic_filters_valid_decisions_and_records_audit(tool: bool) -> None:
    comments = [comment("bad"), comment("good", start=23)]
    llm = FakeLLM(
        decision(("bad", "factually_contradicted", "line_21 = 21"), ("good", "keep", ""), tool=tool)
    )
    stats = RunStats()
    kept, dropped = await review_comments(llm, comments, [source()], Settings(), stats=stats)
    assert kept == [comments[1]] and dropped[0].comment == comments[0]
    assert dropped[0].reason == "factually_contradicted" and dropped[0].reasoning
    assert stats.critic_filtered == 1 and stats.llm_calls == 1 and stats.total_tokens == 30


async def test_critic_has_independent_context_and_exact_source_margin() -> None:
    llm = FakeLLM(decision(("one", "keep", "")))
    token = review_context.set("PRIVATE_REVIEWER_EXPLORATION")
    try:
        await review_comments(llm, [comment(end=24)], [source()], Settings(), stats=RunStats())
    finally:
        review_context.reset(token)
    request = llm.requests[0]
    assert len(request["messages"]) == 2 and "PRIVATE_REVIEWER_EXPLORATION" not in json.dumps(
        request
    )
    item = json.loads(request["messages"][1]["content"])["untrusted_findings"][0]
    assert item["source_start_line"] == 2
    assert item["source_context"].splitlines()[0] == "line_2 = 2"
    assert item["source_context"].splitlines()[-1] == "line_44 = 44"
    assert item["diff"] == source().raw_patch
    schema = request["tools"][0]["function"]["parameters"]
    assert list(schema["properties"]) == ["analysis", "drop_ids"]
    assert list(CriticDecision.model_fields) == ["analysis", "drop_ids"]


async def test_ordinary_findings_may_be_removed_for_code_not_found_but_not_nitpick() -> None:
    llm = FakeLLM(decision(("one", "code_not_found", "")))
    kept, dropped = await review_comments(
        llm, [comment()], [source()], Settings(), stats=RunStats()
    )
    assert not kept and dropped[0].reason == "code_not_found"
    # nitpick_only is no longer an allowed verdict and fails open (keeps findings).
    candidate = comment()
    kept_nit, dropped_nit = await review_comments(
        FakeLLM(decision(("one", "nitpick_only", ""))),
        [candidate],
        [source()],
        Settings(),
        stats=RunStats(),
    )
    assert kept_nit == [candidate] and not dropped_nit
    schema = json.dumps(CriticDecision.model_json_schema())
    assert "nitpick_only" not in schema


@pytest.mark.parametrize(
    "values",
    [
        {"category": "security"},
        {"severity": "high"},
        {"content": "A race condition"},
        {"content": "None causes a crash"},
        {"content": "Resource leak"},
        {"content": "跨文件签名不兼容"},
    ],
)
async def test_protected_findings_require_source_contradiction(values: Any) -> None:
    candidate = comment(**values)
    kept, dropped = await review_comments(
        FakeLLM(decision(("one", "code_not_found", ""))),
        [candidate],
        [source()],
        Settings(),
        stats=RunStats(),
    )
    assert kept == [candidate] and not dropped
    kept, dropped = await review_comments(
        FakeLLM(decision(("one", "factually_contradicted", "line_21 = 21"))),
        [candidate],
        [source()],
        Settings(),
        stats=RunStats(),
    )
    assert not kept and len(dropped) == 1


async def test_unquoted_source_cannot_support_contradiction() -> None:
    candidate = comment(category="security")
    kept, dropped = await review_comments(
        FakeLLM(decision(("one", "factually_contradicted", "invented guard"))),
        [candidate],
        [source()],
        Settings(),
        stats=RunStats(),
    )
    assert kept == [candidate] and not dropped


async def test_protection_includes_evidence_and_unclosed_resource_wording() -> None:
    for content, evidence in [
        ("An actionable issue", "This is a resource leak on each request"),
        ("The handle is never closed on this path", "Source evidence"),
    ]:
        candidate = comment(content=content, evidence=evidence)
        kept, dropped = await review_comments(
            FakeLLM(decision(("one", "code_not_found", ""))),
            [candidate],
            [source()],
            Settings(),
            stats=RunStats(),
        )
        assert kept == [candidate] and not dropped


async def test_many_findings_are_batched_to_leave_room_for_analysis() -> None:
    class BatchLLM(FakeLLM):
        async def complete(
            self, messages: Any, tools: Any, *, max_output_tokens: int
        ) -> LLMResponse:
            items = json.loads(messages[1]["content"])["untrusted_findings"]
            assert len(items) <= 4 and max_output_tokens >= 256 * len(items)
            self.requests.append(items)
            return decision(*[(item["finding"]["id"], "keep", "") for item in items])

    llm, comments, stats = BatchLLM(), [comment(str(i)) for i in range(10)], RunStats()
    assert await review_comments(llm, comments, [source()], Settings(), stats=stats) == (
        comments,
        [],
    )
    assert [len(items) for items in llm.requests] == [4, 4, 2] and stats.llm_calls == 3


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"analysis":[{"comment_id":"one","verdict":"nitpick_only","reasoning":" "}],"drop_ids":["one"]}',
        '{"analysis":[],"drop_ids":["one"]}',
        '{"analysis":[{"comment_id":"unknown","verdict":"keep","reasoning":"ok"}],"drop_ids":[]}',
        '{"analysis":[{"comment_id":"one","verdict":"keep","reasoning":"ok"}],"drop_ids":["one"]}',
        '{"analysis":[{"comment_id":"one","verdict":"unsupported","reasoning":"ok"}],"drop_ids":["one"]}',
    ],
)
async def test_invalid_critic_output_keeps_all_findings(raw: str) -> None:
    candidate, stats = comment(), RunStats()
    kept, dropped = await review_comments(
        FakeLLM(LLMResponse(content=raw, input_tokens=10, output_tokens=5)),
        [candidate],
        [source()],
        Settings(),
        stats=stats,
    )
    assert kept == [candidate] and not dropped and stats.llm_calls == 1
    assert not stats.errors


async def test_critic_failure_is_fail_open_and_still_charged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    candidate, stats = comment(), RunStats()
    llm = FakeLLM(LLMRequestError("secret error", 3, 200, 100))
    kept, dropped = await review_comments(llm, [candidate], [source()], Settings(), stats=stats)
    assert kept == [candidate] and not dropped and stats.critic_filtered == 0
    assert stats.llm_calls == 3 and stats.total_tokens == 300 and not stats.errors
    assert "keeping findings" in caplog.text and "secret error" not in caplog.text


async def test_empty_unresolved_missing_source_and_tiny_context_skip_calls() -> None:
    llm = FakeLLM()
    assert await review_comments(llm, [], [], Settings(), stats=RunStats()) == ([], [])
    candidate = comment(start=None)
    assert await review_comments(llm, [candidate], [source()], Settings(), stats=RunStats()) == (
        [candidate],
        [],
    )
    file = source()
    file.new_content = None
    assert await review_comments(llm, [comment()], [file], Settings(), stats=RunStats()) == (
        [comment()],
        [],
    )
    # Tiny context window skips Critic safely (fail-open).
    await review_comments(
        llm, [comment()], [source()], Settings(context_window=100), stats=RunStats()
    )
    assert not llm.requests

    # Exhausted token budget does NOT skip Critic (runs via final_submission_scope).
    from review_agent.llm.budget import BudgetClient

    approving = FakeLLM(LLMResponse(tool_calls=[ToolCall("approve_all_comments", "{}")]))
    exhausted_client = BudgetClient(approving, budget=1)
    exhausted_client.spent = 100
    kept, dropped = await review_comments(
        exhausted_client,
        [comment()],
        [source()],
        Settings(max_tokens_budget=1),
        stats=RunStats(input_tokens=100),
    )
    assert len(approving.requests) == 1 and len(kept) == 1 and not dropped


async def test_duplicate_ids_do_not_remove_multiple_findings() -> None:
    candidates, llm = [comment(), comment(start=23)], FakeLLM()
    assert await review_comments(llm, candidates, [source()], Settings(), stats=RunStats()) == (
        candidates,
        [],
    )
    assert not llm.requests


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ((1, 1), (1, 1), True),
        ((1, 1), (2, 2), False),
        ((1, 4), (2, 5), False),  # exactly 3/5 = 0.6
        ((1, 4), (2, 4), True),
        ((1, 4), (5, 8), False),
        ((2, 2), (1, 4), False),
        ((1, 4), (2, 2), False),
    ],
)
def test_overlap_boundaries(a: Any, b: Any, expected: bool) -> None:
    assert overlaps(comment(start=a[0], end=a[1]), comment(start=b[0], end=b[1])) is expected


def test_dedup_keeps_highest_severity_and_preserves_other_files_or_unresolved() -> None:
    candidates = [
        comment("low", severity="low"),
        comment("critical", severity="critical"),
        comment("other", path="other.py"),
        comment("unknown", start=None),
        comment("unknown2", start=None),
    ]
    assert [item.id for item in deduplicate(candidates)] == [
        "critical",
        "other",
        "unknown",
        "unknown2",
    ]
    assert len(candidates) == 5


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    def git(*args: str) -> None:
        subprocess.run(
            [
                "git",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "user.name=Offline",
                "-c",
                "user.email=offline@example.invalid",
                *args,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )

    git("init", "--quiet")
    file = tmp_path / "app.py"
    file.write_text("def f(value):\n    return value\n", encoding="utf-8", errors="replace")
    git("add", "--all")
    git("commit", "--quiet", "-m", "base")
    file.write_text(
        "def f(value):\n    if value is None:\n        return ''\n    return value.name.lower()\n",
        encoding="utf-8",
        errors="replace",
    )
    return tmp_path


def reviewer_result() -> LLMResponse:
    candidates = []
    for identifier, severity, content in [
        ("null", "high", "value is None causes a crash"),
        ("bug", "medium", "name may be None; lower() crashes"),
        ("style", "low", "Prefer a nicer variable name"),
        ("bug-copy", "medium", "name may be None; lower() crashes"),
    ]:
        candidates.append(
            {
                "id": identifier,
                "path": "app.py",
                "existing_code": "return value.name.lower()",
                "content": content,
                "evidence": "source",
                "severity": severity,
                "category": "bug",
            }
        )
    return LLMResponse(
        tool_calls=[
            ToolCall("submit_comment", json.dumps({"comments": candidates})),
            ToolCall("task_done", '{"summary":"done"}'),
        ],
        input_tokens=20,
        output_tokens=10,
    )


def critic_result() -> LLMResponse:
    return decision(
        ("null", "factually_contradicted", "if value is None:\n        return ''"),
        ("bug", "keep", ""),
        ("style", "code_not_found", ""),
        ("bug-copy", "keep", ""),
    )


async def test_pipeline_critic_then_dedup_and_disabled_baseline(repo: Path) -> None:
    llm = FakeLLM(reviewer_result(), critic_result())
    report = await pipeline.review_local(repo, llm=llm, settings=Settings(enable_static_scan=False, max_review_passes=1))
    assert [item.id for item in report.comments] == ["bug"]
    assert [item.comment.id for item in report.dropped_comments] == ["null", "style"]
    assert report.comments[0].start_line == 4 and report.stats.critic_filtered == 2
    assert (
        report.stats.llm_calls == 2 and report.stats.total_tokens == 60 and not report.stats.errors
    )
    assert not llm.closed  # Caller-owned clients remain caller-owned.
    llm = FakeLLM(reviewer_result())
    baseline = await pipeline.review_local(
        repo, llm=llm, settings=Settings(enable_static_scan=False, enable_critic=False, max_review_passes=1)
    )
    assert len(llm.requests) == 1 and not baseline.dropped_comments
    assert [item.id for item in baseline.comments] == ["null"]


def test_local_cli_displays_critic_audit_and_exports_json(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLLM(reviewer_result(), critic_result())
    monkeypatch.setattr(pipeline, "create_llm_gateway", lambda settings: llm)
    monkeypatch.setattr(cli, "load_config", lambda: Settings(enable_static_scan=False, max_review_passes=1))
    output = repo / "report.json"
    result = CliRunner().invoke(cli.app, ["local", "--repo", str(repo), "--json-out", str(output)])
    assert result.exit_code == 0, result.output
    assert "Critic filtered: 2" in result.output and "factually_contradicted" in result.output
    assert "code_not_found" in result.output and llm.closed
    data = json.loads(output.read_text(encoding="utf-8", errors="replace"))
    assert data["stats"]["critic_filtered"] == 2 and len(data["dropped_comments"]) == 2
    print(result.output)


async def test_critic_approve_all_comments_shortcut_keeps_all_findings() -> None:
    comments = [comment("one"), comment("two", start=23)]
    llm = FakeLLM(
        LLMResponse(
            tool_calls=[ToolCall("approve_all_comments", "{}")],
            input_tokens=40,
            output_tokens=10,
        )
    )
    stats = RunStats()
    kept, dropped = await review_comments(llm, comments, [source()], Settings(), stats=stats)
    assert kept == comments and not dropped and stats.critic_filtered == 0
    tool_names = [tool["function"]["name"] for tool in llm.requests[0]["tools"]]
    assert tool_names == ["submit_critic_review", "approve_all_comments"]



def test_cli_no_critic_disables_only_verification(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = FakeLLM(reviewer_result())
    monkeypatch.setattr(pipeline, "create_llm_gateway", lambda settings: llm)
    monkeypatch.setattr(cli, "load_config", lambda: Settings(enable_static_scan=False, max_review_passes=1))
    result = CliRunner().invoke(cli.app, ["local", "--repo", str(repo), "--no-critic"])
    assert result.exit_code == 0 and len(llm.requests) == 1
    assert "Critic filtered: 0" in result.output
