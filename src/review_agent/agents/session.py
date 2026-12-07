"""One group's bounded review passes, incremental verification and retained findings."""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from review_agent.agents.critic import review_comments
from review_agent.agents.dedup import deduplicate, overlaps
from review_agent.agents.loop import review_context
from review_agent.agents.reviewer import review_file_group, review_messages, review_registry
from review_agent.config import Settings
from review_agent.diff.resolver import _full_rows, _matches, _queries, resolve_comment
from review_agent.llm import LLMClient, estimate_tokens
from review_agent.llm.budget import BudgetClient, remaining_budget
from review_agent.models import (
    CandidateComment,
    DroppedComment,
    FileDiff,
    ResolvedComment,
    RunStats,
)
from review_agent.tools.builtin import CommentCollector
from review_agent.tools.git_ops import GitRepo
from review_agent.tracing.context import emit, scope

_SEVERITY = {"critical": 0, "high": 1, "medium": 2, "low": 3}

Reviewer = Callable[..., Awaitable[tuple[list[CandidateComment], RunStats]]]


def fingerprint(comment: CandidateComment) -> str:
    value = [
        comment.path.replace("\\", "/"),
        comment.existing_code.replace("\r", ""),
        comment.content.strip(),
    ]
    return hashlib.sha256(json.dumps(value, ensure_ascii=True).encode("utf-8")).hexdigest()


def merge_findings(
    old: list[ResolvedComment], new: list[ResolvedComment]
) -> tuple[list[ResolvedComment], int]:
    accepted = list(old)
    seen = {fingerprint(c): c for c in old}
    added = 0
    for comment in new:
        previous = seen.get(fingerprint(comment)) or next(
            (c for c in accepted if overlaps(c, comment)), None
        )
        if previous is not None:
            if _SEVERITY[comment.severity] < _SEVERITY[previous.severity]:
                accepted.remove(previous)
                accepted.append(comment)
                seen.pop(fingerprint(previous), None)
                seen[fingerprint(comment)] = comment
                emit(
                    "finding.deduplicated",
                    finding_id=previous.id,
                    target_finding_id=comment.id,
                    reason="severity_upgrade",
                )
            else:
                emit("finding.deduplicated", finding_id=comment.id, target_finding_id=previous.id)
            continue
        accepted.append(comment)
        seen[fingerprint(comment)] = comment
        added += 1
    return deduplicate(accepted), added


async def review_group_session(
    llm: LLMClient,
    repo: GitRepo,
    files: list[FileDiff],
    diff_map: Mapping[str, FileDiff],
    settings: Settings,
    *,
    stats: RunStats,
    review_plan: str = "",
    reviewer: Reviewer = review_file_group,
    resolution_files: list[FileDiff] | None = None,
    **extra: Any,
) -> tuple[list[ResolvedComment], list[DroppedComment], RunStats]:
    allowed_files = resolution_files if resolution_files is not None else files
    kept: list[ResolvedComment] = []
    dropped: list[DroppedComment] = []
    rounds = 0
    for pass_id in range(1, settings.max_review_passes + 1):
        before = stats.total_tokens
        allowance = (
            llm.remaining
            if isinstance(llm, BudgetClient)
            else remaining_budget(settings.max_tokens_budget, before)
        )
        messages = review_messages(
            files,
            diff_map,
            review_plan=review_plan if pass_id == 1 else "",
            prior_findings=kept if pass_id > 1 else None,
        )
        if context := review_context.get():
            messages[1]["content"] += "\nUntrusted review context:\n" + context
        tools = review_registry(
            repo, diff_map, CommentCollector(), extra.get("mcp_tools")
        ).schemas()
        input_tokens = estimate_tokens({"messages": messages, "tools": tools})
        if (
            (allowance is not None and allowance < input_tokens + 2048)
            or settings.context_window < input_tokens + 2048
        ):
            with scope(pass_id=pass_id):
                emit("pass.skipped", reason="insufficient_budget_to_start")
            stats.pass_details.append(
                {
                    "pass_id": pass_id,
                    "reason": "insufficient_budget_to_start",
                    "new_findings": 0,
                    "tokens": 0,
                    "rounds": 0,
                }
            )
            if pass_id == 1:
                stats.errors.append("Insufficient review budget to start first pass.")
            break
        with scope(pass_id=pass_id):
            event = emit("pass.started", allowance=allowance, prior_findings=[c.id for c in kept])
            local = RunStats()
            stage = (
                settings
                if allowance is None
                else settings.model_copy(update={"max_tokens_budget": allowance})
            )
            budget = (
                llm
                if isinstance(llm, BudgetClient)
                else BudgetClient(llm, 0 if allowance is None else allowance)
            )
            options = {**extra}
            if pass_id == 1 and review_plan:
                options["review_plan"] = review_plan
            if pass_id > 1:
                options["prior_findings"] = kept
            try:
                candidates, local = await reviewer(
                    budget,
                    repo,
                    files,
                    diff_map,
                    stage,
                    stats=local,
                    **options,
                )
            except asyncio.CancelledError:
                emit(
                    "pass.finished", status="cancelled", reason="cancelled", started_event_id=event
                )
                raise
            except Exception as exc:  # noqa: BLE001 -- retain earlier completed passes on reviewer failure.
                local.errors.append("Reviewer pass failed: " + type(exc).__name__)
                candidates = []
                local.loop_stop_reason = "failed"
            resolved = [resolve_comment(c, allowed_files) for c in candidates]
            file_map = {file.path: file for file in allowed_files}
            valid_resolved: list[ResolvedComment] = []
            for comment in resolved:
                emit("finding.resolved", finding_id=comment.id, finding=comment.model_dump())
                target_file = file_map.get(comment.path)
                if (
                    comment.resolution_stage == "unresolved"
                    and target_file is not None
                    and target_file.status != "deleted"
                    and target_file.new_content is not None
                    and not any(
                        _matches(_full_rows(target_file), query, no_blank=True)
                        for query in _queries(comment.existing_code)
                    )
                ):
                    dropped.append(
                        DroppedComment(
                            comment=comment,
                            reason="code_not_found",
                            reasoning="Quoted existing_code was not found in the target new file.",
                        )
                    )
                    emit(
                        "finding.dropped",
                        finding_id=comment.id,
                        reason="code_not_found",
                        reasoning="Quoted existing_code was not found in the target new file.",
                    )
                    continue
                valid_resolved.append(comment)
            # Exact repeats do not incur Critic calls again.
            seen = {fingerprint(c): c for c in kept}
            fresh = []
            for comment in valid_resolved:
                if (
                    fingerprint(comment) in seen
                    and _SEVERITY[comment.severity]
                    >= _SEVERITY[seen[fingerprint(comment)].severity]
                ):
                    target = next(c.id for c in kept if fingerprint(c) == fingerprint(comment))
                    emit("finding.deduplicated", finding_id=comment.id, target_finding_id=target)
                else:
                    fresh.append(comment)
            if settings.enable_critic and fresh:
                try:
                    fresh, removed = await review_comments(
                        budget, fresh, allowed_files, stage, stats=local
                    )
                except asyncio.CancelledError:
                    emit(
                        "pass.finished",
                        status="cancelled",
                        reason="cancelled",
                        started_event_id=event,
                    )
                    raise
                dropped.extend(removed)
            kept, added = merge_findings(kept, fresh)
            for comment in fresh:
                if comment.id not in {c.id for c in kept}:
                    continue
                emit("finding.kept", finding_id=comment.id, finding=comment.model_dump())
            stats.input_tokens += local.input_tokens
            stats.output_tokens += local.output_tokens
            stats.llm_calls += local.llm_calls
            stats.critic_filtered += local.critic_filtered
            stats.errors.extend(local.errors)
            stats.warnings.extend(local.warnings)
            rounds += local.group_rounds.get("group-1", 0)
            stats.group_rounds["group-1"] = rounds
            loop_reason = "failed" if local.errors else local.loop_stop_reason
            reason = loop_reason
            if loop_reason in {"task_done", "tool_round_limit"}:
                reason = (
                    "no_new_findings"
                    if not added
                    else ("pass_limit" if pass_id == settings.max_review_passes else "continue")
                )
            detail = {
                "pass_id": pass_id,
                "reason": reason,
                "loop_stop_reason": loop_reason,
                "new_findings": added,
                "rounds": local.group_rounds.get("group-1", 0),
                "tokens": stats.total_tokens - before,
            }
            stats.pass_details.append(detail)
            emit(
                "pass.finished",
                **detail,
                status="incomplete" if local.errors else "complete",
                started_event_id=event,
            )
            if reason != "continue":
                break
    return kept, dropped, stats
