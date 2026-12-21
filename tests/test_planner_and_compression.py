"""Task 6 offline tests: grouping, compression, static hints and isolated concurrency."""

import asyncio
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from review_agent import pipeline
from review_agent.agents.loop import (
    _compact_correction,
    compress_history,
    review_context,
    run_agent_loop,
)
from review_agent.agents.planner import plan_groups, plan_review_risks
from review_agent.agents.reviewer import review_file_group
from review_agent.config import Settings
from review_agent.diff.parser import parse_diff
from review_agent.llm import LLMRequestError, LLMResponse, ToolCall, estimate_tokens
from review_agent.models import RunStats, StaticFinding
from review_agent.tools import static_scan
from review_agent.tools.registry import ToolRegistry


class FakeLLM:
    def __init__(self, *results: LLMResponse | Exception) -> None:
        self.results = list(results)
        self.requests: list[dict[str, Any]] = []

    async def complete(
        self, messages: Any, tools: Any, *, max_output_tokens: int, tool_choice: str | None = None
    ) -> LLMResponse:
        self.requests.append(
            deepcopy({"messages": messages, "tools": tools, "limit": max_output_tokens})
        )
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def response(content: str) -> LLMResponse:
    return LLMResponse(content=content, input_tokens=30, output_tokens=10)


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


def files(count: int = 4) -> list[Any]:
    return parse_diff(
        "".join(
            f"diff --git a/f{i}.py b/f{i}.py\n--- a/f{i}.py\n+++ b/f{i}.py\n"
            "@@ -1 +1 @@\n-old = 1\n+print(undefined)\n"
            for i in range(count)
        )
    )


async def test_small_change_skips_planner() -> None:
    llm, changed = FakeLLM(), files(3)
    groups = await plan_groups(llm, changed, Settings(), stats=RunStats())
    assert groups == [changed] and not llm.requests
    assert await plan_groups(llm, [], Settings(), stats=RunStats()) == []
    # < 4 files with >= 200 changed lines splits per file without calling the grouping LLM.
    heavy = files(3)
    for file in heavy:
        file.insertions, file.deletions = 50, 30
    assert await plan_groups(llm, heavy, Settings(), stats=RunStats()) == [[f] for f in heavy]
    assert not llm.requests


@pytest.mark.parametrize(
    "sizes,expected",
    [([99], False), ([100], True), ([99, 99], False), ([99, 101], True), ([100, 100], True)],
)
async def test_risk_plan_thresholds_and_raw_diff(sizes: list[int], expected: bool) -> None:
    changed, stats = files(len(sizes)), RunStats()
    for file, size in zip(changed, sizes, strict=True):
        file.insertions, file.deletions = size, 0
    llm = FakeLLM(response("Summary: change\n1. [high] inspect callers → code_search old"))
    plan = await plan_review_risks(llm, changed, ["other.py"], Settings(), stats)
    assert bool(plan) == expected and stats.llm_calls == int(expected)
    if expected:
        request = llm.requests[0]
        assert not request["tools"]
        content = request["messages"][1]["content"]
        assert changed[0].raw_patch in content
        assert "<review_files>" in content
        assert "<other_changed_files>" not in content
        assert "other.py" not in content


async def test_risk_plan_failure_and_low_budget_fail_open() -> None:
    changed, stats = files(1), RunStats()
    changed[0].insertions = 100
    llm = FakeLLM(LLMRequestError("offline", 2, 100, 30))
    assert await plan_review_risks(llm, changed, [], Settings(), stats) == ""
    assert stats.total_tokens == 130 and stats.llm_calls == 2 and not stats.errors
    llm = FakeLLM()
    assert await plan_review_risks(
        llm, changed, [], Settings(max_tokens_budget=100), RunStats()
    ) == ""
    assert not llm.requests


async def test_pipeline_passes_risk_plan_and_charges_group_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = files(1)
    changed[0].insertions = 100
    llm = FakeLLM(response("Summary: inspect boundary"))
    monkeypatch.setattr(pipeline, "_prepare", lambda *args: (object(), changed, changed, [], []))
    monkeypatch.setattr(pipeline, "_read_rules", lambda repo: "")

    async def review(
        client: Any, repo: Any, group: Any, diffs: Any, settings: Settings, *,
        stats: RunStats, review_plan: str,
    ) -> tuple[list[Any], RunStats]:
        assert review_plan == "Summary: inspect boundary"
        assert stats.total_tokens == 0 and stats.llm_calls == 0
        assert settings.max_tokens_budget == 199960
        stats.input_tokens += 20
        stats.llm_calls += 1
        return [], stats

    monkeypatch.setattr(pipeline, "review_file_group", review)
    report = await pipeline.review_local(
        "ignored",
        llm=llm,
        settings=Settings(
            max_tokens_budget=200_000,
            enable_static_scan=False,
            enable_critic=False,
            max_review_passes=1,
        ),
    )
    assert report.stats.total_tokens == 60 and report.stats.llm_calls == 2
    assert not report.stats.errors


async def test_reviewer_receives_multiline_diffs_plan_and_other_paths() -> None:
    changed = files(2)
    changed[0].path = 'a"b.py'
    llm = FakeLLM(LLMResponse(tool_calls=[ToolCall("task_done", '{"summary":"done"}')]))
    await review_file_group(
        llm, SimpleNamespace(), changed[:1], {f.path: f for f in changed}, Settings(),
        review_plan="Summary: verify callers",
    )
    prompt = llm.requests[0]["messages"][1]["content"]
    assert changed[0].raw_patch in prompt and "\\n" not in prompt
    assert "<review_files>" in prompt and "<other_changed_files>" in prompt
    assert '"f1.py"' in prompt and "### Review Plan\nSummary: verify callers" in prompt
    system = llm.requests[0]["messages"][0]["content"]
    assert "every file" in system and "immediately" in system


async def test_structured_compression_retains_more_than_2048_characters() -> None:
    sections = ["Identified Code Issues", "Tool Call Conclusions", "Completed Tasks",
                "Pending Tasks", "Current Focus"]
    summary = "\n".join("### " + name + "\n" + "evidence " * 60 for name in sections)
    assert 2048 < len(summary) < 4096
    llm = FakeLLM(response(summary))
    compact = await compress_history(llm, history(), [], Settings(context_window=12000), RunStats())
    assert summary in compact[1]["content"]
    for section in sections:
        assert "### " + section in llm.requests[0]["messages"][0]["content"]


async def test_grouping_uses_only_metadata_covers_missing_and_removes_duplicates() -> None:
    fenced = '```json\n[{"label": "core", "files": [2, 0, 2]}, {"label": "aux", "files": [0, 1]}]\n```'
    llm, changed, stats = FakeLLM(response(fenced)), files(), RunStats()
    groups = await plan_groups(llm, changed, Settings(), stats=stats)
    assert [[file.path for file in group] for group in groups] == [
        ["f2.py", "f0.py"],
        ["f1.py"],
        ["f3.py"],
    ]
    prompt = json.dumps(llm.requests)
    assert "undefined" not in prompt and "old = 1" not in prompt and '"patch"' not in prompt
    assert "[0] MODIFIED f0.py (+1/-1)" in llm.requests[0]["messages"][1]["content"]
    assert "semantically related clusters" in llm.requests[0]["messages"][0]["content"]
    assert stats.llm_calls == 1 and stats.total_tokens == 40


@pytest.mark.parametrize("value", ["not json", "{}", "[[true]]", "[[-1]]", "[[99]]", '["bad"]'])
async def test_invalid_plans_fall_back_without_losing_files(value: str) -> None:
    changed = files()
    groups = await plan_groups(FakeLLM(response(value)), changed, Settings(), stats=RunStats())
    assert groups == [[file] for file in changed]


async def test_planner_failure_is_charged_and_falls_back() -> None:
    stats, changed = RunStats(), files()
    llm = FakeLLM(LLMRequestError("offline", 3, 200, 100))
    groups = await plan_groups(llm, changed, Settings(), stats=stats)
    assert groups == [[file] for file in changed] and stats.llm_calls == 3
    assert stats.total_tokens == 300 and not stats.errors


async def test_planner_budget_and_size_guards() -> None:
    llm, changed = FakeLLM(), files()
    groups = await plan_groups(llm, changed, Settings(max_tokens_budget=1), stats=RunStats())
    assert len(groups) == 4 and not llm.requests
    changed = files(23)
    llm = FakeLLM(response(json.dumps([{"label": "all", "files": list(range(23))}])))
    groups = await plan_groups(llm, changed, Settings(), stats=RunStats())
    assert [len(group) for group in groups] == [10, 10, 3]
    # Oversized groups pack greedily under context_window // 2 instead of exploding to 1-per-group.
    packed = files(5)
    for file in packed:
        file.raw_patch = _token_text(4000)
    groups = await plan_groups(
        FakeLLM(response('[{"label": "bulk", "files": [0, 1, 2, 3, 4]}]')),
        packed,
        Settings(context_window=20000),
        stats=RunStats(),
    )
    assert [len(group) for group in groups] == [2, 2, 1]
    # Files individually exceeding half the window still isolate safely without dropping.
    for file in packed:
        file.raw_patch = _token_text(6000)
    groups = await plan_groups(
        FakeLLM(response('[{"label": "bulk", "files": [0, 1, 2, 3, 4]}]')),
        packed,
        Settings(context_window=20000),
        stats=RunStats(),
    )
    assert [len(group) for group in groups] == [1, 1, 1, 1, 1]


def history() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = [
        {"role": "system", "content": "frozen system"},
        {"role": "user", "content": "frozen diff\n<previous_exploration_summary>literal code"},
    ]
    for i in range(6):
        call = ToolCall("file_read", '{"path":"f0.py"}', f"call_{i}")
        result.extend(
            [
                LLMResponse(content=f"round {i}", tool_calls=[call]).to_message(),
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": f"evidence {i}:" + _token_text(1800),
                },
            ]
        )
    return result


async def test_compression_preserves_frozen_prompts_and_two_complete_rounds() -> None:
    original, stats = history(), RunStats()
    llm = FakeLLM(response("f0.py: old evidence; next inspect callers"))
    compact = await compress_history(llm, original, [], Settings(context_window=12000), stats)
    assert compact[0] == original[0]
    assert compact[1]["content"].startswith(original[1]["content"])
    assert compact[2:] == original[-4:] and original == history()
    assert "<previous_exploration_summary>" in compact[1]["content"]
    request = json.loads(llm.requests[0]["messages"][1]["content"])
    assert request["interactions"] == original[2:-4]
    assert not llm.requests[0]["tools"] and stats.total_tokens == 40
    assert estimate_tokens(compact) < estimate_tokens(original)


@pytest.mark.parametrize("window", [20000, 100000])
async def test_below_threshold_does_not_summarize(window: int) -> None:
    llm, original = FakeLLM(), history()
    assert (
        await compress_history(llm, original, [], Settings(context_window=window), RunStats())
        == original
    )
    assert not llm.requests


async def test_low_remaining_budget_alone_does_not_trigger_premature_compression() -> None:
    original = history()
    settings = Settings(context_window=64000, max_tokens_budget=32000)
    stats = RunStats(input_tokens=2000)
    llm = FakeLLM()
    llm.max_attempts = 3
    assert estimate_tokens({"messages": original, "tools": []}) < settings.context_window * 0.7
    assert estimate_tokens({"messages": original, "tools": []}) > (32000 - 2000) * 0.35
    compact = await compress_history(llm, original, [], settings, stats, frozen=original[:2])
    assert not llm.requests and compact == original and stats.total_tokens == 2000
    assert stats.loop_stop_reason != "compression_limit"


async def test_compact_correction_keeps_previously_compressed_evidence() -> None:
    original = history()
    frozen = deepcopy(original[:2])
    llm = FakeLLM(response("UNIQUE_CROSS_FILE_BUG_EVIDENCE: caller passes None"))
    compressed = await compress_history(
        llm, original, [], Settings(context_window=12000), RunStats(), frozen=frozen
    )
    compressed.extend([{"role": "assistant", "content": "I still want to explore"}])
    correction = _compact_correction(compressed, frozen, [], ceiling=4000)
    assert correction[:2] == frozen
    assert "UNIQUE_CROSS_FILE_BUG_EVIDENCE" in json.dumps(correction)
    assert estimate_tokens({"messages": correction, "tools": []}) <= 4000


async def test_shared_global_budget_and_unlimited_mode_across_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = files(4)
    seen_clients: list[Any] = []
    seen_budgets: list[int] = []
    monkeypatch.setattr(pipeline, "_prepare", lambda *args: (object(), changed, changed, [], []))
    monkeypatch.setattr(pipeline, "_read_rules", lambda repo: "")

    async def review(
        client: Any, repo: Any, group: Any, diffs: Any, settings: Settings, *, stats: RunStats
    ) -> tuple[list[Any], RunStats]:
        seen_clients.append(client)
        seen_budgets.append(settings.max_tokens_budget)
        stats.input_tokens += 10
        stats.llm_calls += 1
        return [], stats

    monkeypatch.setattr(pipeline, "review_file_group", review)
    # Unlimited (default 0): every group gets unlimited budget (0), no slicing.
    report = await pipeline.review_local(
        "ignored",
        llm=FakeLLM(response("[[0],[1,2,3]]")),
        settings=Settings(enable_static_scan=False, enable_critic=False, max_review_passes=1),
    )
    assert not report.stats.errors and seen_budgets == [0, 0]
    assert seen_clients[0].shared is seen_clients[1].shared and seen_clients[0].remaining is None

    # Positive global budget: groups share ONE SharedBudget pool rather than diff-sliced shares.
    seen_clients.clear()
    seen_budgets.clear()
    report2 = await pipeline.review_local(
        "ignored",
        llm=FakeLLM(response("[[0],[1,2,3]]")),
        settings=Settings(
            max_tokens_budget=100_000,
            enable_static_scan=False,
            enable_critic=False,
            max_review_passes=1,
        ),
    )
    assert not report2.stats.errors
    assert seen_clients[0].shared is seen_clients[1].shared
    assert seen_clients[0].budget == 100_000
    assert all(b > 90_000 for b in seen_budgets)


async def test_summary_failure_preserves_history_and_charges_usage() -> None:
    llm, original, stats = FakeLLM(LLMRequestError("timeout", 2, 100, 20)), history(), RunStats()
    result = await compress_history(llm, original, [], Settings(context_window=12000), stats)
    assert result == original and stats.llm_calls == 2 and stats.total_tokens == 120
    llm = FakeLLM()
    assert (
        await compress_history(
            llm, original, [], Settings(context_window=12000, max_tokens_budget=1), RunStats()
        )
        == original
    )
    assert not llm.requests


def test_missing_scanners_and_nonpython_files_are_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(static_scan.shutil, "which", lambda name: None)
    assert static_scan.scan_files(files()) == []
    monkeypatch.setattr(static_scan.shutil, "which", lambda name: name)
    changed = files(1)
    changed[0].path = "notes.txt"
    changed[0].new_content = "never execute this"
    monkeypatch.setattr(
        static_scan.subprocess, "run", lambda *args, **kwargs: pytest.fail("must skip")
    )
    assert static_scan.scan_files(changed) == []


def test_static_scans_receive_source_not_pr_paths_and_filter_near_changed_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[Any, Any]] = []
    monkeypatch.setattr(static_scan.shutil, "which", lambda path: path)

    def run(command: Any, **kwargs: Any) -> Any:
        observed.append((command, kwargs))
        if "--isolated" in command:
            payload = [
                {"location": {"row": line}, "code": "F821", "message": "undefined"}
                for line in [1, 80]
            ]
        else:
            payload = {
                "results": [
                    {
                        "line_number": 1,
                        "test_id": "B101",
                        "issue_severity": "HIGH",
                        "issue_text": "assert",
                    }
                ]
            }
        return SimpleNamespace(returncode=1, stdout=json.dumps(payload))

    monkeypatch.setattr(static_scan.subprocess, "run", run)
    changed = files(1)
    changed[0].new_content = "print(undefined)\n"
    result = static_scan.scan_files(changed)
    assert [(hint.tool, hint.path, hint.line) for hint in result] == [
        ("ruff", "f0.py", 1),
        ("bandit", "f0.py", 1),
    ]
    assert result[1].severity == "high"
    for command, options in observed:
        assert Path(command[0]).is_absolute() and command[-1] == "-"
        assert options["input"] == changed[0].new_content and options["encoding"] == "utf-8"
        assert options["errors"] == "replace" and options["timeout"] == 10
        assert "shell" not in options


@pytest.mark.parametrize(
    "error", [FileNotFoundError(), subprocess.TimeoutExpired("ruff", 10), ValueError()]
)
def test_scanner_failures_are_optional(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    monkeypatch.setattr(static_scan.shutil, "which", lambda path: path)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(static_scan.subprocess, "run", broken)
    changed = files(1)
    changed[0].new_content = "print(undefined)"
    assert static_scan.scan_files(changed) == []


async def test_pipeline_concurrency_group_isolation_context_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = files()
    llm = FakeLLM(response("[[0],[1],[2],[3]]"))
    active = maximum = 0
    contexts: list[Any] = []
    budgets: list[int] = []
    monkeypatch.setattr(pipeline, "_prepare", lambda *args: (object(), changed, changed, [], []))
    monkeypatch.setattr(pipeline, "_read_rules", lambda repo: "project conventions")
    monkeypatch.setattr(
        pipeline,
        "scan_files",
        lambda files: [
            StaticFinding(
                tool="ruff",
                path="f0.py",
                line=1,
                rule_id="F821",
                message="undefined",
                severity="low",
            )
        ],
    )

    async def review(
        client: Any, repo: Any, group: Any, diffs: Any, settings: Any, *, stats: Any
    ) -> Any:
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        contexts.append((group[0].path, json.loads(review_context.get())))
        budgets.append(settings.max_tokens_budget)
        stats.llm_calls = 1
        stats.input_tokens = 10
        stats.group_rounds["group-1"] = 1
        try:
            await asyncio.sleep(0.01)
            if group[0].path == "f1.py":
                raise RuntimeError("group failure")
            return [], stats
        finally:
            active -= 1

    monkeypatch.setattr(pipeline, "review_file_group", review)
    report = await pipeline.review_local("ignored", llm=llm, settings=Settings(max_concurrency=2))
    assert maximum == 2 and len(contexts) == 4 and review_context.get() == ""
    assert sum(budgets) + 40 <= 200000 and report.stats.llm_calls == 5
    assert report.stats.total_tokens == 80 and len(report.stats.group_rounds) == 4
    assert len(report.stats.errors) == 1 and "group 2" in report.stats.errors[0]
    for path, context in contexts:
        assert context["repository_rules"] == "project conventions"
        assert bool(context["static_hints"]) == (path == "f0.py")


def test_repository_rules_are_bounded_and_use_safe_repo_reads() -> None:
    class Repo:
        def file_read(self, path: str) -> str:
            assert path in {".reviewrules", "AGENTS.md"}
            return "规则" * 5000

    assert len(pipeline._read_rules(Repo())) == 4000


def test_optional_context_cannot_fill_the_model_window() -> None:
    hints = [
        StaticFinding(
            tool="ruff", path="f0.py", line=1, rule_id="F821", message="x" * 2000, severity="low"
        )
        for _ in range(100)
    ]
    context = pipeline._prompt_context("规则" * 4000, hints, 12000)
    assert context and estimate_tokens(context) <= 3000
    assert len(json.loads(context)["repository_rules"]) <= 4000
    assert pipeline._prompt_context("rules", hints, 100) == ""


def test_scanner_discovery_uses_installation_scripts_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observed: list[str] = []
    monkeypatch.setattr(static_scan.sysconfig, "get_path", lambda name: str(tmp_path / "Scripts"))
    monkeypatch.setattr(static_scan.shutil, "which", lambda path: observed.append(path))
    assert static_scan.scan_files([]) == []
    assert len(observed) == 2 and all(
        Path(path).parent == tmp_path / "Scripts" for path in observed
    )


async def test_loop_really_compresses_and_still_reaches_task_done() -> None:
    class NoArgs(BaseModel):
        pass

    class ExploringLLM:
        def __init__(self) -> None:
            self.reads = self.summaries = 0
            self.requests: list[Any] = []

        async def complete(
            self, messages: Any, tools: Any, *, max_output_tokens: int
        ) -> LLMResponse:
            self.requests.append(deepcopy(messages))
            if not tools:
                self.summaries += 1
                return response("f0.py evidence remains; inspect remaining callers")
            self.reads += 1
            name = "task_done" if self.reads > 6 else "file_read"
            return LLMResponse(tool_calls=[ToolCall(name, "{}")], input_tokens=30, output_tokens=10)

    registry = ToolRegistry()
    registry.register("file_read", "read", NoArgs, lambda params: _token_text(1800), builtin=True)
    registry.register("submit_comment", "submit", NoArgs, lambda params: "submitted", builtin=True)
    registry.register("task_done", "done", NoArgs, lambda params: "done", builtin=True)
    llm = ExploringLLM()
    stats = await run_agent_loop(llm, registry, history()[:2], Settings(context_window=11000))
    assert llm.summaries > 0 and llm.reads == 7 and not stats.errors
    assert stats.llm_calls == llm.reads + llm.summaries
    # The initial source includes a literal summary marker: it must survive intact.
    assert all(
        request[1]["content"].startswith(history()[1]["content"])
        for request in llm.requests
        if request[0]["content"] == "frozen system"
    )


async def test_owned_group_gateways_are_parallel_closed_and_construction_errors_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = files()
    created: list[Any] = []
    active = maximum = factory_calls = 0
    monkeypatch.setattr(pipeline, "_prepare", lambda *args: (object(), changed, changed, [], []))
    monkeypatch.setattr(pipeline, "_read_rules", lambda repo: "rules")

    class Client:
        def __init__(self, settings: Settings, planning: bool) -> None:
            self.settings, self.planning, self.closed = settings, planning, False

        async def complete(
            self, messages: Any, tools: Any, *, max_output_tokens: int
        ) -> LLMResponse:
            nonlocal active, maximum
            if self.planning:
                return response("[[0],[1],[2],[3]]")
            active += 1
            maximum = max(maximum, active)
            try:
                await asyncio.sleep(0.01)
                assert "Untrusted review context:" in messages[1]["content"]
                return LLMResponse(
                    tool_calls=[ToolCall("task_done", '{"summary":"done"}')],
                    input_tokens=30,
                    output_tokens=10,
                )
            finally:
                active -= 1

        async def aclose(self) -> None:
            self.closed = True

    def factory(settings: Settings) -> Client:
        nonlocal factory_calls
        factory_calls += 1
        if factory_calls == 3:
            raise ValueError("one provider cannot initialize")
        result = Client(settings, planning=factory_calls == 1)
        created.append(result)
        return result

    monkeypatch.setattr(pipeline, "create_llm_gateway", factory)
    report = await pipeline.review_local(
        "ignored", settings=Settings(enable_static_scan=False, max_concurrency=2)
    )
    assert maximum == 2 and len(created) == 4 and all(client.closed for client in created)
    assert len(report.stats.errors) == 1 and "group 2" in report.stats.errors[0]
    assert report.stats.llm_calls == 4 and len(report.stats.group_rounds) == 4
    assert sum(client.settings.max_tokens_budget for client in created[1:]) < 200000


async def test_real_git_pipeline_metadata_plan_to_all_four_reviewers(tmp_path: Path) -> None:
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
    for i in range(4):
        (tmp_path / f"f{i}.py").write_text("value = 1\n", encoding="utf-8", errors="replace")
    (tmp_path / "AGENTS.md").write_text("Project convention", encoding="utf-8", errors="replace")
    git("add", "--all")
    git("commit", "--quiet", "-m", "base")
    for i in range(4):
        (tmp_path / f"f{i}.py").write_text("value = 2\n", encoding="utf-8", errors="replace")
    done = lambda: LLMResponse(
        tool_calls=[ToolCall("task_done", '{"summary":"done"}')], input_tokens=30, output_tokens=10
    )
    llm = FakeLLM(response("[[0],[1],[2],[3]]"), *[done() for _ in range(4)])
    report = await pipeline.review_local(
        tmp_path, llm=llm, settings=Settings(enable_static_scan=False)
    )
    assert not report.stats.errors and report.stats.llm_calls == 5
    assert report.stats.group_rounds == {f"group-{i}": 1 for i in range(1, 5)}
    assert all(
        "Project convention" in request["messages"][1]["content"] for request in llm.requests[1:]
    )



async def test_compression_events_link_the_actual_summary_request(tmp_path: Path) -> None:
    from review_agent.models import ReviewReport
    from review_agent.tracing.client import ObservedClient
    from review_agent.tracing.recorder import read_events
    from review_agent.tracing.run import record_run
    original = history()
    report = ReviewReport()
    settings = Settings(context_window=12000,trace_dir=tmp_path)
    with record_run(settings,report):
        await compress_history(ObservedClient(FakeLLM(response("summary"))),original,[],settings,RunStats())
    events, _ = read_events(Path(report.stats.trace_path)/"events.jsonl")
    start = next(e for e in events if e.type == "compression.started")
    request = next(e for e in events if e.type == "llm.request")
    assert request.parent_event_id == start.event_id


@pytest.mark.parametrize("content,finish", [("", "stop"),("too long"*1000,"stop"),("unfinished","length")])
async def test_invalid_compression_keeps_history_and_signals_safe_finish(content: str, finish: str) -> None:
    original, stats = history(), RunStats()
    llm = FakeLLM(LLMResponse(content=content,input_tokens=10,output_tokens=5,finish_reason=finish))
    compact = await compress_history(llm,original,[],Settings(context_window=12000),stats)
    assert compact == original and stats.loop_stop_reason == "compression_limit"


async def test_fast_model_routes_all_auxiliary_stages_and_keeps_reviewer_on_main_model() -> None:
    from review_agent.agents.critic import review_comments
    from review_agent.models import ResolvedComment

    class RecordingLLM:
        def __init__(self, *results: LLMResponse) -> None:
            self.results = list(results)
            self.models: list[str | None] = []
            self.limits: list[int] = []

        async def complete(
            self,
            messages: Any,
            tools: Any,
            *,
            max_output_tokens: int,
            model: str | None = None,
            tool_choice: str | None = None,
        ) -> LLMResponse:
            self.models.append(model)
            self.limits.append(max_output_tokens)
            return self.results.pop(0)

    settings = Settings(llm_model="deep-think-model", llm_fast_model="fast-aux-model", context_window=12000)
    changed = files(4)
    changed[0].insertions = 100
    changed[0].new_content = "print(undefined)\n"
    resolved = ResolvedComment(
        id="c1",
        path="f0.py",
        existing_code="print(undefined)",
        content="undefined name",
        evidence="ev",
        severity="high",
        category="bug",
        start_line=1,
        end_line=1,
        resolution_stage="full_file",
    )
    llm = RecordingLLM(
        response("[[0,1,2,3]]"),
        response("Summary: check\n1. [high] f0.py: undefined -> code_search undefined"),
        response("compressed summary"),
        LLMResponse(tool_calls=[ToolCall("approve_all_comments", "{}")], input_tokens=20, output_tokens=5),
        LLMResponse(tool_calls=[ToolCall("task_done", '{"summary":"done"}')], input_tokens=20, output_tokens=5),
    )
    stats = RunStats()
    await plan_groups(llm, changed, settings, stats=stats)
    await plan_review_risks(llm, [changed[0]], ["f1.py"], settings, stats)
    await compress_history(llm, history(), [], settings, stats)
    await review_comments(llm, [resolved], [changed[0]], settings, stats=stats)
    await review_file_group(llm, SimpleNamespace(), [changed[0]], {"f0.py": changed[0]}, settings)

    assert llm.models == [
        "fast-aux-model",
        "fast-aux-model",
        "fast-aux-model",
        "fast-aux-model",
        None,
    ]
    assert llm.limits[1] <= 1024
