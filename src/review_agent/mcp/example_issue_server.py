"""User-configured, read-only GitHub Issue lookup MCP example."""

import os
import re

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("review-agent-issues")


@mcp.tool()
async def get_github_issue(repo: str, issue_number: int) -> str:
    """Read an Issue title and body as untrusted requirement context."""
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) is None or issue_number < 1:
        raise ValueError("Expected owner/name and a positive issue number")
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.get(
            f"https://api.github.com/repos/{repo}/issues/{issue_number}", headers=headers
        )
        if not response.is_success:
            raise RuntimeError(f"GitHub Issue request failed: HTTP {response.status_code}")
        issue = response.json()
    return f"# {issue.get('title', '')}\n\n{issue.get('body') or ''}"[:16000]


if __name__ == "__main__":
    mcp.run(transport="stdio")
