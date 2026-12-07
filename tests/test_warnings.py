"""Recoverable notices stay visible without masquerading as failed reviews."""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from review_agent import cli, pipeline
from review_agent.config import Settings
from review_agent.diff.parser import parse_diff
from review_agent.github.publisher import render_summary_body
from review_agent.mcp.server import render_report
from review_agent.models import ReviewReport, RunStats


def test_warning_model_defaults_and_rendering() -> None:
    old = RunStats.model_validate({"errors": []})
    old.warnings.append("request omitted")
    assert RunStats().warnings == []
    report = ReviewReport(stats=old)
    assert "警告：request omitted" in render_report(report)
    text = render_summary_body(stats=old, overflow=[], inline_posted=0)
    assert "运行警告：" in text and "request omitted" in text
    assert "未完整完成" not in text
    old.errors.append("budget exceeded")
    assert "未完整完成" in render_report(report)
    assert "未完整完成" in render_summary_body(stats=old, overflow=[], inline_posted=0)


@pytest.mark.parametrize("failed", [False, True])
def test_cli_warning_is_visible_without_failure_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    async def review(*args: Any, **kwargs: Any) -> ReviewReport:
        return ReviewReport(stats=RunStats(
            warnings=["request omitted"], errors=["budget exceeded"] if failed else []
        ))

    monkeypatch.setattr(cli, "load_config", Settings)
    monkeypatch.setattr(cli, "review_local", review)
    result = CliRunner().invoke(cli.app, ["local", "--repo", str(tmp_path)])
    assert result.exit_code == int(failed)
    assert "Warning: request omitted" in result.output


async def test_pipeline_keeps_group_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    files = parse_diff("diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n")
    monkeypatch.setattr(pipeline, "_prepare", lambda *args: (object(), files, files, [], []))
    monkeypatch.setattr(pipeline, "_read_rules", lambda repo: "")

    async def review(*args: Any, stats: RunStats, **kwargs: Any) -> tuple[list[Any], RunStats]:
        stats.warnings.append("request omitted")
        return [], stats

    monkeypatch.setattr(pipeline, "review_file_group", review)
    report = await pipeline.review_local(
        ".", llm=object(), settings=Settings(enable_static_scan=False, enable_critic=False)
    )
    assert report.stats.warnings == ["request omitted"] and not report.stats.errors
