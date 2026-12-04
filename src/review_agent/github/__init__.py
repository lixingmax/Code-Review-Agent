"""GitHub PR publishing: typed REST client and safe comment publisher."""

from review_agent.github.client import (
    GitHubAPIError,
    GitHubAuthError,
    GitHubClient,
    GitHubNotFoundError,
    GitHubRateLimitError,
    GitHubValidationError,
    IssueComment,
    PullFile,
    PullRequestMeta,
    ReviewComment,
)
from review_agent.github.publisher import (
    COMMENT_MARKER,
    SUMMARY_MARKER,
    PublishResult,
    file_diffs_from_pull_files,
    filter_existing,
    partition_comments,
    publish_report,
    render_comment_body,
    render_summary_body,
)

__all__ = [
    "COMMENT_MARKER",
    "SUMMARY_MARKER",
    "GitHubAPIError",
    "GitHubAuthError",
    "GitHubClient",
    "GitHubNotFoundError",
    "GitHubRateLimitError",
    "GitHubValidationError",
    "IssueComment",
    "PublishResult",
    "PullFile",
    "PullRequestMeta",
    "ReviewComment",
    "file_diffs_from_pull_files",
    "filter_existing",
    "partition_comments",
    "publish_report",
    "render_comment_body",
    "render_summary_body",
]
