"""Task 8 offline tests: hunk gating, 422 fallback, dedup and summary upsert."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from review_agent.diff.parser import parse_diff
from review_agent.github.client import (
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
            self.reviews.append(inline)
            return httpx.Response(201, json={"id": len(self.reviews)})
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
    existing = [ReviewComment(id=1, path="app.py", line=10, start_line=8, body="old")]
    fresh, skipped = filter_existing([comment("tight", start=8, end=10)], existing)
    assert [item.id for item in skipped] == ["tight"]
    assert fresh == []

    fresh, skipped = filter_existing([comment("wide", start=2, end=10)], existing)
    assert [item.id for item in fresh] == ["wide"]
    assert skipped == []

    single = [ReviewComment(id=2, path="app.py", line=2, body="old")]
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
        review_comments=[{"id": 5, "path": "app.py", "line": 2, "body": "previous finding"}]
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
