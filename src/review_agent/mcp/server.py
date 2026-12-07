"""Thin stdio MCP facade for Codex; review tools never publish GitHub comments."""

from pathlib import Path

from mcp.server.fastmcp import FastMCP

from review_agent.config import load_config
from review_agent.github.client import GitHubClient
from review_agent.models import ReviewReport
from review_agent.pipeline import review_local

mcp = FastMCP("review-agent")


def render_report(report: ReviewReport) -> str:
    """Keep findings, skipped paths and incomplete-run errors visible to callers."""
    lines = ["# review-agent 审查报告", ""]
    for comment in report.comments:
        location = f"{comment.path}:{comment.start_line}-{comment.end_line}"
        lines.extend([f"## [{comment.severity}] {location}", comment.content, ""])
    if not report.comments:
        lines.append("审查未完整完成。" if report.stats.errors else "未发现需要报告的问题。")
    lines.extend(f"- 错误：{error}" for error in report.stats.errors)
    lines.extend(f"- 警告：{warning}" for warning in report.stats.warnings)
    lines.extend(f"- 跳过 {item.path}：{item.reason}" for item in report.skipped_files)
    lines.append(f"Token: {report.stats.total_tokens} | 模型调用: {report.stats.llm_calls}")
    return "\n".join(lines)


@mcp.tool()
async def review_local_diff(
    repo_path: str, base_ref: str = "HEAD", head_ref: str | None = None,
) -> str:
    """Review tracked local changes or two local commit objects; never edit files."""
    report = await review_local(repo_path, base_ref, head_ref, settings=load_config())
    return render_report(report)


@mcp.tool()
async def review_pr(repo: str, pr_number: int, repo_path: str = ".") -> str:
    """Review a GitHub PR using already-fetched local objects; do not post comments.

    repo_path must contain that repository and its base/head commits. No checkout
    or automatic clone is performed. Missing objects produce an explicit error.
    """
    settings = load_config()
    if settings.github_token is None:
        raise ValueError("GITHUB_TOKEN is required to read PR metadata")
    async with GitHubClient(settings.github_token, repository=repo) as client:
        pull = await client.get_pull(pr_number)
    report = await review_local(
        Path(repo_path), pull.base_sha, pull.head_sha, settings=settings
    )
    return render_report(report)


def serve() -> None:
    """Keep stdout reserved for MCP JSON-RPC messages."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    serve()
