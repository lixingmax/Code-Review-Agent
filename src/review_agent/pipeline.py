"""Filtered, grouped local review with optional static hints and bounded concurrency."""

import asyncio
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path

from review_agent.agents.dedup import deduplicate
from review_agent.agents.loop import review_context
from review_agent.agents.planner import plan_groups, plan_review_risks
from review_agent.agents.reviewer import review_file_group
from review_agent.agents.session import review_group_session
from review_agent.config import Settings, load_config
from review_agent.diff.filter import _sensitive, filter_diffs
from review_agent.diff.parser import parse_diff
from review_agent.llm import LLMClient, create_llm_gateway, estimate_tokens
from review_agent.llm.budget import BudgetClient
from review_agent.mcp.client import MCPToolManager
from review_agent.models import (
    DroppedComment,
    FileDiff,
    ResolvedComment,
    ReviewReport,
    RunStats,
    SkippedFile,
    StaticFinding,
)
from review_agent.tools.git_ops import GitRepo
from review_agent.tools.static_scan import scan_files
from review_agent.tracing.client import ObservedClient
from review_agent.tracing.context import emit, recorder, scope
from review_agent.tracing.run import record_run

logger = logging.getLogger(__name__)


class _ReviewRepo(GitRepo):
    """Prevent context tools from rediscovering renamed sensitive files."""

    blocked_paths: set[str]

    def is_trace(self, path: str) -> bool:
        clean = path.replace("\\", "/").casefold()
        prefix = getattr(self, "trace_prefix", "").casefold()
        return ".review-agent" in clean.split("/") or bool(prefix and (clean == prefix or clean.startswith(prefix+"/")))

    def check_path(self, path: str) -> str:
        if self.is_trace(path):
            raise PermissionError("private process records are not accessible")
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
    trace_path = settings.trace_dir.resolve()
    sink = recorder.get()
    if trace_path == repo.root and sink is not None and sink.path is not None:
        trace_path = sink.path
    repo.trace_prefix = trace_path.relative_to(repo.root).as_posix() if trace_path.is_relative_to(repo.root) else ""
    parsed_diffs = parse_diff(repo.get_diff())
    private = [diff for diff in parsed_diffs if repo.is_trace(diff.path) or (diff.old_path and repo.is_trace(diff.old_path))]
    all_diffs = [diff for diff in parsed_diffs if diff not in private]
    repo.blocked_paths = set()
    for diff in all_diffs:
        paths = [diff.path] + ([diff.old_path] if diff.old_path is not None else [])
        if any(_sensitive(path) for path in paths):
            repo.blocked_paths.update(paths)
    files, skipped = filter_diffs(all_diffs, settings.filters)
    skipped.extend(SkippedFile(path=f.path, reason="private_trace") for f in private)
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


def _read_rules(repo: GitRepo) -> str:
    parts: list[str] = []
    remaining = 4000
    for name in (".reviewrules", "AGENTS.md"):
        try:
            text = repo.file_read(name)[:remaining]
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            continue
        parts.append(text)
        remaining -= len(text)
        if remaining <= 0:
            break
    return "\n".join(parts)[:4000]


def _prompt_context(rules: str, hints: list[StaticFinding], window: int) -> str:
    """Bound optional evidence so it cannot crowd the initial diff out of context."""
    ceiling = min(8000, window // 4)
    selected: list[dict[str, object]] = []
    data: dict[str, object] = {"repository_rules": rules[:4000], "static_hints": []}
    context = json.dumps(data, ensure_ascii=False)
    while estimate_tokens(context) > ceiling:
        text = str(data["repository_rules"])
        if not text:
            return ""
        data["repository_rules"] = text[: len(text) // 2]
        context = json.dumps(data, ensure_ascii=False)
    for hint in hints:
        items = [*selected, hint.model_dump()]
        candidate = json.dumps({**data, "static_hints": items}, ensure_ascii=False)
        if estimate_tokens(candidate) > ceiling:
            break
        selected = items
        data["static_hints"], context = selected, candidate
    return context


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
    report = ReviewReport()
    with record_run(settings, report, repo=str(repo_path), base_ref=base_ref, head_ref=head_ref):
        try:
            repo, all_diffs, files, skipped, errors = await asyncio.to_thread(
                _prepare, repo_path, base_ref, head_ref, settings
            )
            sample = {"base_sha": getattr(repo, "base_ref", base_ref),
                      "head_sha": getattr(repo, "head_ref", head_ref),
                      "sample_sha256": hashlib.sha256(json.dumps(
                          [{"path": f.path, "patch": f.raw_patch, "new_content": f.new_content} for f in files],
                          ensure_ascii=False, sort_keys=True).encode("utf-8", errors="replace")).hexdigest()}
            if sink := recorder.get():
                sink.update_manifest(sample)
            emit("run.prepared", sample=sample, base_sha=getattr(repo, "base_ref", base_ref),
                 head_sha=getattr(repo, "head_ref", head_ref), paths=[f.path for f in files])
            report.skipped_files = skipped
            report.stats.errors.extend(errors)
            if not files:
                return report
            gateway = create_llm_gateway(settings) if llm is None else None
            client = ObservedClient(gateway if gateway is not None else llm)
            try:
                async with MCPToolManager(settings.mcp_servers) as mcp_tools:
                    return await _run_review(repo, all_diffs, files, settings, report, client, gateway, mcp_tools)
            finally:
                if gateway is not None:
                    await gateway.aclose()
        finally:
            report.stats.duration_seconds = time.monotonic() - started


async def _run_review(
    repo: GitRepo,
    all_diffs: list[FileDiff],
    files: list[FileDiff],
    settings: Settings,
    report: ReviewReport,
    client: LLMClient,
    gateway: LLMClient | None,
    mcp_tools: MCPToolManager,
) -> ReviewReport:
    """Run the existing pipeline inside the lifetime of optional MCP connections."""
    try:
        hints = await asyncio.to_thread(scan_files, files) if settings.enable_static_scan else []
    except Exception as exc:  # noqa: BLE001 -- optional scanners must not stop review.
        logger.warning("Static scanning unavailable: %s", type(exc).__name__)
        hints = []
    rules = await asyncio.to_thread(_read_rules, repo)
    groups = await plan_groups(client, files, settings, stats=report.stats)
    emit("grouping.finished", groups=[[f.path for f in group] for group in groups])
    remaining = max(0, settings.max_tokens_budget - report.stats.total_tokens)
    # Keep a shared reserve for independent verification after all groups finish.
    review_budget = remaining  # Each group session reserves its own incremental Critic budget.
    allowances = _group_budgets(groups, review_budget)
    semaphore = asyncio.Semaphore(settings.max_concurrency)
    diff_map = {file.path: file for file in all_diffs}

    async def review_group(
        index: int, group: list[FileDiff]
    ) -> tuple[list[ResolvedComment], RunStats]:
        stats = RunStats()
        allowance = allowances[index - 1]
        if allowance < 1:
            stats.errors.append("Insufficient review budget for this group.")
            return [], stats
        group_settings = settings.model_copy(update={"max_tokens_budget": allowance})
        async with semaphore:
            # Independent gateways allow actual concurrent LLM calls without multiplying budget.
            owned = None
            paths = {file.path for file in group}
            token = review_context.set(
                _prompt_context(
                    rules,
                    [hint for hint in hints if hint.path in paths],
                    settings.context_window,
                )
            )
            try:
                if gateway is not None and len(groups) > 1:
                    owned = create_llm_gateway(group_settings)
                group_client = BudgetClient(ObservedClient(owned) if owned is not None else client, allowance)
                review_plan = await plan_review_risks(
                    group_client, group, list(diff_map), group_settings, stats
                )
                extra = {"mcp_tools": mcp_tools} if settings.mcp_servers else {}
                if review_plan:
                    extra["review_plan"] = review_plan
                comments, dropped, result_stats = await review_group_session(
                    group_client,
                    repo,
                    group,
                    diff_map,
                    group_settings,
                    stats=stats,
                    reviewer=review_file_group,
                    resolution_files=files,
                    **extra,
                )
                group_dropped[index] = dropped
                return comments, result_stats
            except Exception as exc:
                if len(groups) == 1:
                    raise
                logger.warning("Reviewer group %s failed: %s", index, type(exc).__name__)
                stats.errors.append(f"Reviewer group {index} failed: {type(exc).__name__}")
                return [], stats
            finally:
                review_context.reset(token)
                if owned is not None:
                    try:
                        await owned.aclose()
                    except Exception as exc:  # noqa: BLE001 -- preserve other groups on close failure.
                        stats.errors.append(
                            f"Reviewer group {index} close failed: {type(exc).__name__}"
                        )

    group_dropped: dict[int, list[DroppedComment]] = {}

    async def traced_group(index: int, group: list[FileDiff]) -> tuple[list[ResolvedComment], RunStats]:
        with scope(group_id=f"group-{index}"):
            emit("group.started", paths=[f.path for f in group], allowance=allowances[index-1])
            try:
                result = await review_group(index, group)
            except asyncio.CancelledError:
                emit("group.finished", status="cancelled")
                raise
            except Exception:
                emit("group.finished", status="failed")
                raise
            emit("group.finished", status="incomplete" if result[1].errors else "complete",
                 findings=len(result[0]), tokens=result[1].total_tokens)
            return result

    tasks = [asyncio.create_task(traced_group(i, group)) for i, group in enumerate(groups, 1)]
    try:
        results = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    candidates: list[ResolvedComment] = []
    for index, (comments, stats) in enumerate(results, 1):
        candidates.extend(comments)
        report.stats.input_tokens += stats.input_tokens
        report.stats.output_tokens += stats.output_tokens
        report.stats.llm_calls += stats.llm_calls
        report.stats.critic_filtered += stats.critic_filtered
        report.stats.errors.extend(f"Reviewer group {index}: {error}" for error in stats.errors)
        report.stats.warnings.extend(stats.warnings)
        report.stats.pass_details.extend({**d, "group_id": f"group-{index}"} for d in stats.pass_details)
        report.stats.group_rounds[f"group-{index}"] = stats.group_rounds.get("group-1", 0)
    report.dropped_comments = [c for group in group_dropped.values() for c in group]
    report.comments = deduplicate(candidates)
    retained = {c.id for c in report.comments}
    for comment in candidates:
        if comment.id not in retained:
            emit("finding.deduplicated", finding_id=comment.id, reason="cross_group_overlap")
    return report


def _group_budgets(groups: list[list[FileDiff]], budget: int) -> list[int]:
    """Assign a small floor then distribute every remaining token by diff weight."""
    if not groups:
        return []
    budget = max(0, budget)
    floor = min(4096, budget // (2 * len(groups)))
    weights = [max(1, estimate_tokens([f.raw_patch for f in group])) for group in groups]
    distributable = budget - floor * len(groups)
    total = sum(weights)
    shares = [floor + distributable * weight // total for weight in weights]
    order = sorted(
        range(len(groups)), key=lambda i: distributable * weights[i] % total, reverse=True
    )
    for i in order[: budget - sum(shares)]:
        shares[i] += 1
    return shares
