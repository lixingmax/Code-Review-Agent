"""Safe PR publishing: hunk verification, anti-spam dedup and 422 degradation."""

import logging
from typing import Literal

from pydantic import Field

from review_agent.diff.parser import parse_diff
from review_agent.github.client import (
    GitHubClient,
    GitHubValidationError,
    PullFile,
    PullRequestMeta,
    ReviewComment,
)
from review_agent.models import DataModel, FileDiff, ResolvedComment, ReviewReport, RunStats

logger = logging.getLogger(__name__)

SUMMARY_MARKER = "<!-- review-agent-summary -->"
COMMENT_MARKER = "<!-- review-agent-comment -->"
MAX_SUGGESTION_LINES = 15
MAX_BODY_CHARS = 60_000
SummaryAction = Literal["created", "updated", "dry_run"]


class InlinePreview(DataModel):
    path: str
    start_line: int
    end_line: int
    body: str


class PublishResult(DataModel):
    inline_candidates: int = 0
    inline_posted: int = 0
    demoted: int = 0
    skipped_duplicates: int = 0
    summary_action: SummaryAction
    summary_body: str
    inline_previews: list[InlinePreview] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def file_diffs_from_pull_files(files: list[PullFile]) -> list[FileDiff]:
    """Rebuild parsible FileDiff hunks from GitHub's per-file patch strings.

    GitHub omits `diff --git` headers, so each patch gets a synthetic header.
    Unparsable or truncated patches are skipped rather than failing publication.
    """
    diffs: list[FileDiff] = []
    for file in files:
        if not file.patch or file.status == "removed":
            continue
        header = (
            f"diff --git a/{file.filename} b/{file.filename}\n"
            f"--- a/{file.filename}\n"
            f"+++ b/{file.filename}\n"
        )
        try:
            diffs.extend(parse_diff(header + file.patch + "\n"))
        except ValueError as exc:
            logger.warning("Skipping unparsable patch for %s: %s", file.filename, exc)
    return diffs


def partition_comments(
    comments: list[ResolvedComment], file_diffs: list[FileDiff]
) -> tuple[list[ResolvedComment], list[ResolvedComment]]:
    """Split comments into same-hunk inline candidates and summary overflow."""
    inline: list[ResolvedComment] = []
    overflow: list[ResolvedComment] = []
    for comment in comments:
        if _inside_single_hunk(comment, file_diffs):
            inline.append(comment)
        else:
            overflow.append(comment)
    return inline, overflow


def _inside_single_hunk(comment: ResolvedComment, file_diffs: list[FileDiff]) -> bool:
    if (
        comment.resolution_stage == "unresolved"
        or comment.start_line is None
        or comment.end_line is None
    ):
        return False
    for file in file_diffs:
        if file.path != comment.path:
            continue
        for hunk in file.hunks:
            new_lines = {line.new_line for line in hunk.lines if line.new_line is not None}
            if comment.start_line in new_lines and comment.end_line in new_lines:
                return True
    return False


def filter_existing(
    comments: list[ResolvedComment], existing: list[ReviewComment]
) -> tuple[list[ResolvedComment], list[ResolvedComment]]:
    """Drop comments overlapping an already published one (same IoU rule as dedup)."""
    fresh: list[ResolvedComment] = []
    skipped: list[ResolvedComment] = []
    for comment in comments:
        if any(_overlaps_existing(comment, item) for item in existing):
            skipped.append(comment)
        else:
            fresh.append(comment)
    return fresh, skipped


def _overlaps_existing(comment: ResolvedComment, existing: ReviewComment) -> bool:
    if COMMENT_MARKER not in existing.body or existing.line is None:
        return False
    if existing.path.replace("\\", "/") != comment.path:
        return False
    if comment.start_line is None or comment.end_line is None:
        return False
    end = existing.line
    start = existing.start_line if existing.start_line is not None else end
    if start is None or end is None:
        return False
    return _spans_overlap(comment.start_line, comment.end_line, start, end)


def _spans_overlap(first_start: int, first_end: int, second_start: int, second_end: int) -> bool:
    """Mirror agents.dedup.overlaps: single/multi never clash; IoU must exceed 0.6."""
    if (first_start == first_end) != (second_start == second_end):
        return False
    if first_start == first_end:
        return first_start == second_start
    intersection = max(0, min(first_end, second_end) - max(first_start, second_start) + 1)
    union = max(first_end, second_end) - min(first_start, second_start) + 1
    return intersection * 5 > union * 3


def _suggestion_block(comment: ResolvedComment) -> str:
    code = (comment.suggestion_code or "").strip("\n")
    if not code.strip():
        return ""
    if comment.suggestion_valid and len(code.splitlines()) <= MAX_SUGGESTION_LINES:
        return f"```suggestion\n{code}\n```"
    old_lines = comment.existing_code.strip("\n").splitlines()
    new_lines = code.splitlines()
    diff = [f"- {line}" if line else "-" for line in old_lines]
    diff += [f"+ {line}" if line else "+" for line in new_lines]
    return "```diff\n" + "\n".join(diff) + "\n```"


def render_comment_body(comment: ResolvedComment) -> str:
    parts = [f"**[{comment.severity} · {comment.category}]**", "", comment.content.strip()]
    suggestion = _suggestion_block(comment)
    if suggestion:
        parts.extend(["", suggestion])
    parts.extend(["", COMMENT_MARKER])
    return "\n".join(parts)


def _location(comment: ResolvedComment) -> str:
    if comment.start_line is None or comment.end_line is None:
        return f"`{comment.path}`（未能定位到行号）"
    if comment.start_line == comment.end_line:
        return f"`{comment.path}:{comment.start_line}`"
    return f"`{comment.path}:{comment.start_line}-{comment.end_line}`"


def render_summary_body(
    *,
    stats: RunStats,
    overflow: list[ResolvedComment],
    inline_posted: int,
    skipped_duplicates: int = 0,
) -> str:
    """Render the marker-tagged summary; the marker is how re-runs find it again."""
    lines = [
        SUMMARY_MARKER,
        "## review-agent 审查报告",
        "",
        f"- 行级评论：{inline_posted} 条",
        f"- 汇总问题：{len(overflow)} 条",
        f"- 已跳过重复评论：{skipped_duplicates} 条",
        (
            f"- 耗时：{stats.duration_seconds:.1f}s · Token：{stats.total_tokens} · "
            f"模型调用：{stats.llm_calls}"
        ),
        "",
    ]
    if stats.warnings:
        lines.extend(["运行警告：", *[f"- {w}" for w in stats.warnings], ""])
    if stats.errors:
        lines.extend(["审查未完整完成，以下结果仅供参考：", *[f"- {e}" for e in stats.errors], ""])
    if not overflow and not stats.errors:
        empty = (
            "全部问题均已作为行级评论发布。" if inline_posted
            else "已有问题已在之前的评论中报告。" if skipped_duplicates
            else "本次未发现需要报告的问题。"
        )
        lines.append(empty)
    for comment in overflow:
        lines.extend(
            [
                "<details>",
                (
                    f"<summary><b>{_location(comment)}</b> "
                    f"[{comment.severity} · {comment.category}]</summary>"
                ),
                "",
                comment.content.strip(),
            ]
        )
        suggestion = _suggestion_block(comment)
        if suggestion:
            lines.extend(["", suggestion])
        lines.extend(["", "</details>", ""])
    body = "\n".join(lines).rstrip() + "\n"
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n\n…（内容过长已截断）\n"
    return body


def _payload(comment: ResolvedComment) -> dict[str, object]:
    assert comment.start_line is not None and comment.end_line is not None
    payload: dict[str, object] = {
        "path": comment.path,
        "body": render_comment_body(comment),
        "line": comment.end_line,
        "side": "RIGHT",
    }
    if comment.start_line != comment.end_line:
        payload["start_line"] = comment.start_line
        payload["start_side"] = "RIGHT"
    return payload


async def _post_reviews(
    client: GitHubClient,
    pr: PullRequestMeta,
    comments: list[ResolvedComment],
) -> tuple[list[ResolvedComment], list[ResolvedComment]]:
    """On 422 validate in disposable drafts, then publish one valid batch."""
    posted: list[ResolvedComment] = []
    demoted: list[ResolvedComment] = []
    if not comments:
        return posted, demoted
    try:
        await client.create_review(
            pr.number, commit_id=pr.head_sha, comments=[_payload(c) for c in comments]
        )
        return comments, demoted
    except GitHubValidationError:
        pass

    async def attempt(batch: list[ResolvedComment]) -> None:
        if not batch:
            return
        try:
            draft = await client.create_review(
                pr.number,
                commit_id=pr.head_sha,
                comments=[_payload(comment) for comment in batch],
                pending=True,
            )
            await client.delete_pending_review(pr.number, int(draft["id"]))
            posted.extend(batch)
        except GitHubValidationError:
            if len(batch) == 1:
                logger.warning(
                    "GitHub rejected %s:%s; moving it to the summary",
                    batch[0].path,
                    batch[0].start_line,
                )
                demoted.append(batch[0])
                return
            logger.warning("GitHub rejected a batch of %s inline comments; bisecting", len(batch))
            middle = len(batch) // 2
            await attempt(batch[:middle])
            await attempt(batch[middle:])

    await attempt(comments)
    if posted:
        try:
            await client.create_review(
                pr.number, commit_id=pr.head_sha, comments=[_payload(c) for c in posted]
            )
        except GitHubValidationError:
            # The PR may have changed between validation and final publication.
            demoted.extend(posted)
            posted = []
    return posted, demoted


async def _upsert_summary(
    client: GitHubClient, pr_number: int, body: str
) -> Literal["created", "updated"]:
    comments = await client.list_issue_comments(pr_number)
    existing = next((comment for comment in comments if SUMMARY_MARKER in comment.body), None)
    if existing is None:
        await client.create_issue_comment(pr_number, body)
        return "created"
    await client.update_issue_comment(existing.id, body)
    return "updated"


def _preview(comment: ResolvedComment) -> InlinePreview:
    assert comment.start_line is not None and comment.end_line is not None
    return InlinePreview(
        path=comment.path,
        start_line=comment.start_line,
        end_line=comment.end_line,
        body=render_comment_body(comment),
    )


async def publish_report(
    report: ReviewReport,
    *,
    client: GitHubClient,
    pr: PullRequestMeta,
    file_diffs: list[FileDiff],
    dry_run: bool = False,
) -> PublishResult:
    """Publish a ReviewReport, degrading unsafe inline comments into the summary."""
    inline, overflow = partition_comments(report.comments, file_diffs)
    existing = [] if dry_run else await client.list_review_comments(pr.number)
    fresh, skipped = filter_existing(inline, existing)
    previews = [_preview(comment) for comment in fresh]
    demoted: list[ResolvedComment] = []
    if dry_run:
        posted = fresh
        action: SummaryAction = "dry_run"
    else:
        posted, demoted = await _post_reviews(client, pr, fresh)
    summary_body = render_summary_body(
        stats=report.stats,
        overflow=[*overflow, *demoted],
        inline_posted=len(posted),
        skipped_duplicates=len(skipped),
    )
    if not dry_run:
        action = await _upsert_summary(client, pr.number, summary_body)
    return PublishResult(
        inline_candidates=len(inline),
        inline_posted=len(posted),
        demoted=len(demoted),
        skipped_duplicates=len(skipped),
        summary_action=action,
        summary_body=summary_body,
        inline_previews=previews,
        errors=list(report.stats.errors),
    )
