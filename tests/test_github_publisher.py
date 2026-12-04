"""Task 8 offline tests: hunk gating, 422 fallback, dedup and summary upsert."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from review_agent import cli
from review_agent.config import Settings
from review_agent.diff.parser import parse_diff
from review_agent.github.client import (
    GitHubAPIError,
    GitHubClient,
    GitHubValidationError,
    PullFile,
    PullRequestMeta,
    ReviewComment,
)
from review_agent.github.publisher import (
    COMMENT_MARKER,
    SUMMARY_MARKER,
    file_diffs_from_pull_files,
    filter_existing,
    partition_comments,
    publish_report,
    render_comment_body,
    render_summary_body,
)
from review_agent.models import ResolvedComment, ReviewReport, RunStats

PATCH = (
    "@@ -1,3 +1,4 @@\n"
    " import os\n"
    '+SECRET = "x"\n'
    " def main():\n"
    "     pass\n"
    "@@ -20,2 +21,3 @@\n"
    " def tail():\n"
    "+    risky()\n"
    "     return 1\n"
)
PR = PullRequestMeta(number=1, title="test", base_sha="base-sha", head_sha="head-sha")


def make_diffs():
    header = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
    return parse_diff(header + PATCH)


def comment(identifier: str = "c1", start: int | None = 2, end: int | None = None, **values: Any):
    data: dict[str, Any] = {
        "id": identifier,
        "path": "app.py",
        "existing_code": 'SECRET = "x"',
        "content": f"问题 {identifier}",
        "evidence": "见源码",
        "severity": "high",
        "category": "bug",
        "start_line": start,
        "end_line": end if end is not None else start,
        "resolution_stage": "unresolved" if start is None else "hunk_new",
    }
    data.update(values)
    return ResolvedComment(**data)


def report(*comments: ResolvedComment) -> ReviewReport:
    return ReviewReport(
        comments=list(comments),
        stats=RunStats(duration_seconds=1.5, input_tokens=100, output_tokens=20, llm_calls=2),
    )


class FakeGitHub:
    """Records calls and rejects configured new-side lines with HTTP 422."""

    def __init__(
        self,
        *,
        review_comments: list[dict[str, Any]] | None = None,
        issue_comments: list[dict[str, Any]] | None = None,
        reject_lines: set[int] | None = None,
    ) -> None:
        self.review_comments = review_comments or []
        self.issue_comments = issue_comments or []
        self.reject_lines = reject_lines or set()
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.reviews: list[list[dict[str, Any]]] = []
        self.pending_reviews: dict[int, list[dict[str, Any]]] = {}
        self.next_review_id = 1
        self.created_summaries: list[str] = []
        self.updated_summaries: list[tuple[int, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        self.requests.append((request.method, path, body))
        if request.method == "GET" and path.endswith("/pulls/1/files"):
            return httpx.Response(
                200, json=[{"filename": "app.py", "status": "modified", "patch": PATCH}]
            )
        if request.method == "GET" and path.endswith("/pulls/1/comments"):
            return httpx.Response(200, json=self.review_comments)
        if request.method == "GET" and path.endswith("/issues/1/comments"):
            return httpx.Response(200, json=self.issue_comments)
        if request.method == "POST" and path.endswith("/pulls/1/reviews"):
            assert body is not None
            inline = body["comments"]
            if any(int(item["line"]) in self.reject_lines for item in inline):
                return httpx.Response(422, json={"message": "Unprocessable Entity"})
            review_id = self.next_review_id
            self.next_review_id += 1
            if body.get("event") == "COMMENT":
                self.reviews.append(inline)
            else:
                self.pending_reviews[review_id] = inline
            return httpx.Response(201, json={"id": review_id})
        if request.method == "DELETE" and "/pulls/1/reviews/" in path:
            del self.pending_reviews[int(path.rsplit("/", 1)[-1])]
            return httpx.Response(204)
        if request.method == "POST" and path.endswith("/issues/1/comments"):
            assert body is not None
            self.created_summaries.append(body["body"])
            return httpx.Response(201, json={"id": 900 + len(self.created_summaries)})
        if request.method == "PATCH" and "/issues/comments/" in path:
            assert body is not None
            self.updated_summaries.append((int(path.rsplit("/", 1)[-1]), body["body"]))
            return httpx.Response(200, json={"id": 77})
        return httpx.Response(404, json={"message": "not found"})


@asynccontextmanager
async def github_client(fake: FakeGitHub) -> AsyncIterator[GitHubClient]:
    transport = httpx.MockTransport(fake.handler)
    async with httpx.AsyncClient(transport=transport) as http:
        yield GitHubClient(
            "token",
            repository="owner/repo",
            api_url="https://api.github.test",
            client=http,
            max_retries=0,
        )


def test_pull_files_rebuild_hunks_and_skip_removed() -> None:
    diffs = file_diffs_from_pull_files(
        [
            PullFile(filename="app.py", status="modified", patch=PATCH),
            PullFile(filename="gone.py", status="removed", patch=PATCH),
            PullFile(filename="binary.png", status="modified", patch=""),
        ]
    )
    assert [diff.path for diff in diffs] == ["app.py"]
    assert [hunk.new_start for hunk in diffs[0].hunks] == [1, 21]


def test_partition_keeps_only_same_hunk_resolved_comments() -> None:
    inline, overflow = partition_comments(
        [
            comment("valid", start=2, end=3),
            comment("cross", start=2, end=22),
            comment("unresolved", start=None),
            comment("other-file", start=2, path="other.py"),
        ],
        make_diffs(),
    )
    assert [item.id for item in inline] == ["valid"]
    assert {item.id for item in overflow} == {"cross", "unresolved", "other-file"}


def test_suggestion_block_requires_valid_short_code() -> None:
    short = render_comment_body(
        comment(suggestion_code="SECRET = os.environ['SECRET']", suggestion_valid=True)
    )
    assert "```suggestion" in short
    assert "```diff" not in short
    assert COMMENT_MARKER in short

    long_code = "\n".join(f"value_{index} = {index}" for index in range(16))
    long_body = render_comment_body(comment(suggestion_code=long_code, suggestion_valid=True))
    assert "```diff" in long_body
    assert "```suggestion" not in long_body

    invalid = render_comment_body(comment(suggestion_code="SECRET =", suggestion_valid=False))
    assert "```diff" in invalid
    assert "```suggestion" not in invalid


def test_filter_existing_uses_strict_iou_boundary() -> None:
    existing = [ReviewComment(id=1, path="app.py", line=10, start_line=8, body=COMMENT_MARKER)]
    fresh, skipped = filter_existing([comment("tight", start=8, end=10)], existing)
    assert [item.id for item in skipped] == ["tight"]
    assert fresh == []

    fresh, skipped = filter_existing([comment("wide", start=2, end=10)], existing)
    assert [item.id for item in fresh] == ["wide"]
    assert skipped == []

    single = [ReviewComment(id=2, path="app.py", line=2, body=COMMENT_MARKER)]
    fresh, skipped = filter_existing([comment("single", start=2, end=2)], single)
    assert fresh == [] and [item.id for item in skipped] == ["single"]


@pytest.mark.asyncio
async def test_422_demotes_offending_comment_and_retries_valid_batch() -> None:
    fake = FakeGitHub(reject_lines={23})
    comments = [
        comment("good-one", start=2),
        comment("good-two", start=21),
        comment("bad", start=23),
    ]
    async with github_client(fake) as client:
        result = await publish_report(
            report(*comments), client=client, pr=PR, file_diffs=make_diffs()
        )

    posted = [item for review in fake.reviews for item in review]
    assert {item["line"] for item in posted} == {2, 21}
    assert result.inline_candidates == 3
    assert result.inline_posted == 2
    assert result.demoted == 1
    assert result.summary_action == "created"
    assert len(fake.created_summaries) == 1
    summary = fake.created_summaries[0]
    assert SUMMARY_MARKER in summary
    assert "问题 bad" in summary
    assert "问题 good-one" not in summary


@pytest.mark.asyncio
async def test_summary_comment_is_updated_in_place() -> None:
    fake = FakeGitHub(issue_comments=[{"id": 77, "body": f"old report\n{SUMMARY_MARKER}"}])
    async with github_client(fake) as client:
        result = await publish_report(
            report(comment("c1", start=2)), client=client, pr=PR, file_diffs=make_diffs()
        )

    assert result.summary_action == "updated"
    assert fake.created_summaries == []
    assert len(fake.updated_summaries) == 1
    comment_id, body = fake.updated_summaries[0]
    assert comment_id == 77
    assert SUMMARY_MARKER in body
    assert "行级评论：1 条" in body


@pytest.mark.asyncio
async def test_existing_overlapping_comment_is_not_reposted() -> None:
    fake = FakeGitHub(
        review_comments=[{"id": 5, "path": "app.py", "line": 2, "body": COMMENT_MARKER}]
    )
    async with github_client(fake) as client:
        result = await publish_report(
            report(comment("c1", start=2)), client=client, pr=PR, file_diffs=make_diffs()
        )

    assert fake.reviews == []
    assert result.inline_posted == 0
    assert result.skipped_duplicates == 1
    assert "已跳过重复评论：1 条" in fake.created_summaries[0]


@pytest.mark.asyncio
async def test_dry_run_previews_without_touching_comment_apis() -> None:
    fake = FakeGitHub()
    async with github_client(fake) as client:
        result = await publish_report(
            report(comment("inline", start=2), comment("loose", start=None)),
            client=client,
            pr=PR,
            file_diffs=make_diffs(),
            dry_run=True,
        )

    assert fake.requests == []
    assert result.summary_action == "dry_run"
    assert result.inline_posted == 1
    assert [preview.path for preview in result.inline_previews] == ["app.py"]
    assert COMMENT_MARKER in result.inline_previews[0].body
    assert "问题 loose" in result.summary_body
    assert SUMMARY_MARKER in result.summary_body


@pytest.mark.asyncio
async def test_client_maps_pull_metadata_and_422() -> None:
    def metadata_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "number": 7,
                "title": "Fix",
                "base": {"sha": "base", "ref": "main"},
                "head": {"sha": "head", "ref": "feature"},
                "draft": False,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(metadata_handler)) as http:
        client = GitHubClient(
            "token", repository="owner/repo", api_url="https://api.github.test", client=http
        )
        pull = await client.get_pull(7)
    assert (pull.number, pull.base_sha, pull.head_sha) == (7, "base", "head")

    def reject_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"message": "Unprocessable Entity"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject_handler)) as http:
        client = GitHubClient(
            "token", repository="owner/repo", api_url="https://api.github.test", client=http
        )
        with pytest.raises(GitHubValidationError):
            await client.create_review(7, commit_id="head", comments=[{"path": "a.py", "line": 1}])


@pytest.mark.asyncio
async def test_client_retries_transient_get_errors() -> None:
    responses = [
        httpx.Response(502, json={"message": "bad gateway"}),
        httpx.Response(200, json=[{"id": 1, "body": "hello"}]),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GitHubClient(
            "token",
            repository="owner/repo",
            api_url="https://api.github.test",
            client=http,
            max_retries=1,
            backoff_seconds=0,
        )
        comments = await client.list_issue_comments(1)
    assert [item.body for item in comments] == ["hello"]
    assert responses == []


def test_failed_review_summary_exposes_error_instead_of_clean_result() -> None:
    body = render_summary_body(
        stats=RunStats(errors=["LLM request failed"]), overflow=[], inline_posted=0
    )

    assert "LLM request failed" in body
    assert "本次未发现需要报告的问题。" not in body


@pytest.mark.parametrize(
    "old_comment",
    [
        {"line": 2, "body": "Please rename this variable", "user": "alice"},
        {"line": 2, "body": "Another bot's advice", "user": "other-bot[bot]"},
        {
            "line": None,
            "original_line": 2,
            "body": COMMENT_MARKER,
            "user": "github-actions[bot]",
        },
    ],
    ids=["human-comment", "unrelated-bot-comment", "outdated-agent-comment"],
)
@pytest.mark.asyncio
async def test_unrelated_or_outdated_comments_do_not_suppress_new_finding(
    old_comment: dict[str, Any],
) -> None:
    fake = FakeGitHub(review_comments=[{"id": 5, "path": "app.py", **old_comment}])
    async with github_client(fake) as client:
        result = await publish_report(
            report(comment()), client=client, pr=PR, file_diffs=make_diffs()
        )

    assert result.inline_posted == 1
    assert result.skipped_duplicates == 0
    assert len(fake.reviews) == 1


@pytest.mark.asyncio
async def test_review_post_is_not_replayed_after_ambiguous_read_timeout() -> None:
    accepted_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # Simulate GitHub accepting the write before its response is lost.
        accepted_requests.append(request)
        if len(accepted_requests) == 1:
            raise httpx.ReadTimeout("response lost after acceptance", request=request)
        return httpx.Response(201, json={"id": 2})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GitHubClient(
            "token", repository="owner/repo", client=http, max_retries=1, backoff_seconds=0
        )
        try:
            await client.create_review(
                1, commit_id="head", comments=[{"path": "app.py", "line": 2}]
            )
        except GitHubAPIError:
            pass

    assert len(accepted_requests) == 1, "A lost POST response must not duplicate a review"


@pytest.mark.asyncio
async def test_422_recovery_keeps_valid_comments_in_one_published_review() -> None:
    fake = FakeGitHub(reject_lines={23})
    async with github_client(fake) as client:
        result = await publish_report(
            report(
                comment("first", start=2), comment("second", start=21), comment("bad", start=23)
            ),
            client=client,
            pr=PR,
            file_diffs=make_diffs(),
        )

    assert result.inline_posted == 2
    assert result.demoted == 1
    assert {item["line"] for review in fake.reviews for item in review} == {2, 21}
    assert len(fake.reviews) == 1, "422 recovery must not emit several Review notifications"
    assert fake.pending_reviews == {}, "Validation drafts must be cleaned up"


def test_github_command_returns_failure_when_review_pipeline_has_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    fake = FakeGitHub()
    base_handler = fake.handler

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/pulls/1"):
            return httpx.Response(200, json=PR.model_dump())
        return base_handler(request)

    fake.handler = handler

    async def failed_review(*args: Any, **kwargs: Any) -> ReviewReport:
        return ReviewReport(stats=RunStats(errors=["LLM request failed"]))

    monkeypatch.setattr(cli, "load_config", lambda: Settings(github_token="offline-token"))
    monkeypatch.setattr(cli, "GitHubClient", lambda *args, **kwargs: github_client(fake))
    monkeypatch.setattr(cli, "review_local", failed_review)

    result = CliRunner().invoke(
        cli.app, ["github", "--repo", "owner/repo", "--pr", "1", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 1, result.output
    assert "LLM request failed" in result.output


@pytest.mark.asyncio
async def test_all_rejected_comments_go_to_summary_without_published_reviews() -> None:
    fake = FakeGitHub(reject_lines={2, 21})
    async with github_client(fake) as client:
        result = await publish_report(
            report(comment("first", start=2), comment("second", start=21)),
            client=client, pr=PR, file_diffs=make_diffs(),
        )
    assert result.inline_posted == 0
    assert result.demoted == 2
    assert fake.reviews == []
    assert fake.pending_reviews == {}
    assert "问题 first" in result.summary_body and "问题 second" in result.summary_body


@pytest.mark.asyncio
async def test_pr_changes_after_draft_validation_demote_final_batch() -> None:
    fake = FakeGitHub(reject_lines={23})
    original_handler = fake.handler

    def handler(request: httpx.Request) -> httpx.Response:
        response = original_handler(request)
        if request.method == "DELETE":
            # Simulate the once-valid line disappearing before final submission.
            fake.reject_lines.add(2)
        return response

    fake.handler = handler
    async with github_client(fake) as client:
        result = await publish_report(
            report(comment("valid-before-push", start=2), comment("bad", start=23)),
            client=client, pr=PR, file_diffs=make_diffs(),
        )
    assert result.inline_posted == 0
    assert result.demoted == 2
    assert fake.reviews == []
    assert fake.pending_reviews == {}
    assert "问题 valid-before-push" in result.summary_body


@pytest.mark.asyncio
async def test_get_can_retry_read_timeout_without_duplicating_writes() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("lost GET response", request=request)
        return httpx.Response(200, json=[])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GitHubClient(
            "token", repository="owner/repo", client=http, max_retries=1, backoff_seconds=0
        )
        assert await client.list_issue_comments(1) == []
    assert attempts == 2
