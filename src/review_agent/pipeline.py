"""Minimal local pipeline; Planner, static scan, Critic and MCP come in later tasks."""

import asyncio
import subprocess
import time
from pathlib import Path

from review_agent.agents.reviewer import review_file_group
from review_agent.config import Settings, load_config
from review_agent.diff.filter import _sensitive, filter_diffs
from review_agent.diff.parser import parse_diff
from review_agent.diff.resolver import resolve_comment
from review_agent.llm import LLMClient, create_llm_gateway
from review_agent.models import FileDiff, ReviewReport, RunStats, SkippedFile
from review_agent.tools.git_ops import GitRepo


class _ReviewRepo(GitRepo):
    """Prevent context tools from rediscovering renamed sensitive files."""

    blocked_paths: set[str]

    def check_path(self, path: str) -> str:
        clean = super().check_path(path)
        if clean in getattr(self, "blocked_paths", ()):
            raise PermissionError("sensitive rename paths are not accessible")
        return clean


def _prepare(
    repo_path: str | Path,
    base_ref: str,
    head_ref: str | None,
    settings: Settings,
) -> tuple[GitRepo, list[FileDiff], list[FileDiff], list[SkippedFile], list[str]]:
    repo = _ReviewRepo(repo_path, base_ref, head_ref)
    all_diffs = parse_diff(repo.get_diff())
    repo.blocked_paths = set()
    for diff in all_diffs:
        paths = [diff.path] + ([diff.old_path] if diff.old_path is not None else [])
        if any(_sensitive(path) for path in paths):
            repo.blocked_paths.update(paths)
    files, skipped = filter_diffs(all_diffs, settings.filters)
    truncated = {file.path for file in skipped if file.reason == "diff_truncated"}
    errors: list[str] = []
    for file in files:
        if file.status == "deleted" or file.path in truncated:
            continue
        try:
            file.new_content = repo._read(file.path, "new")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            errors.append(f"Full source unavailable for {file.path}: {type(exc).__name__}")
    return repo, all_diffs, files, skipped, errors


async def review_local(
    repo_path: str | Path,
    base_ref: str = "HEAD",
    head_ref: str | None = None,
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
) -> ReviewReport:
    started = time.monotonic()
    settings = settings if settings is not None else load_config()
    repo, all_diffs, files, skipped, errors = await asyncio.to_thread(
        _prepare, repo_path, base_ref, head_ref, settings
    )
    report = ReviewReport(skipped_files=skipped, stats=RunStats(errors=errors))
    if not files:
        report.stats.duration_seconds = time.monotonic() - started
        return report
    gateway = create_llm_gateway(settings) if llm is None else None
    client: LLMClient
    if gateway is not None:
        client = gateway
    else:
        assert llm is not None
        client = llm
    try:
        candidates, report.stats = await review_file_group(
            client,
            repo,
            files,
            {file.path: file for file in all_diffs},
            settings,
            stats=report.stats,
        )
        report.comments = [resolve_comment(candidate, files) for candidate in candidates]
    finally:
        if gateway is not None:
            await gateway.aclose()
        report.stats.duration_seconds = time.monotonic() - started
    return report
