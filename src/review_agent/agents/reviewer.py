"""One reviewer group, using only validated tools and untrusted diff data."""

from collections.abc import Mapping
from xml.sax.saxutils import quoteattr

from review_agent.agents.loop import run_agent_loop
from review_agent.config import Settings
from review_agent.llm import LLMClient
from review_agent.mcp.client import MCPToolManager
from review_agent.models import CandidateComment, FileDiff, RunStats
from review_agent.prompts import load_prompt, render_prompt
from review_agent.tools.builtin import CommentCollector, register_builtin_tools
from review_agent.tools.git_ops import GitRepo
from review_agent.tools.registry import ToolRegistry


def _format_file_sections(files: list[FileDiff], all_changed_paths: list[str]) -> tuple[str, str]:
    paths = {file.path for file in files}
    others = "\n".join(quoteattr(path) for path in all_changed_paths if path not in paths)
    blocks = "\n".join(
        f"<file path={quoteattr(file.path)} status={quoteattr(file.status)}>\n"
        f"{file.raw_patch}\n</file>"
        for file in files
    )
    return others, blocks


def format_group_files(files: list[FileDiff]) -> str:
    """Frame only this group's untrusted diffs without other changed PR paths."""
    _, blocks = _format_file_sections(files, [])
    return f"<review_files>\n{blocks}\n</review_files>"


def format_review_files(files: list[FileDiff], all_changed_paths: list[str]) -> str:
    """Frame untrusted diffs while preserving their original indentation and newlines."""
    others, blocks = _format_file_sections(files, all_changed_paths)
    return (
        f"<other_changed_files>\n{others}\n</other_changed_files>\n"
        f"<review_files>\n{blocks}\n</review_files>"
    )


def _format_prior_findings(prior_findings: list[CandidateComment]) -> str:
    lines: list[str] = []
    for item in prior_findings:
        start = getattr(item, "start_line", None)
        end = getattr(item, "end_line", None)
        loc = f" (lines {start}-{end})" if start is not None and end is not None else ""
        snippet = " ".join(item.existing_code.strip().split())[:200]
        summary = " ".join(item.content.strip().split())[:300]
        lines.append(f"- [{item.severity}/{item.category}] {item.path}{loc}: {summary} | code: `{snippet}`")
    return "\n".join(lines)


def review_messages(
    files: list[FileDiff], diff_map: Mapping[str, FileDiff], *, review_plan: str = "",
    prior_findings: list[CandidateComment] | None = None,
) -> list[dict[str, str]]:
    """One source of truth for preflight and actual reviewer input."""
    others, blocks = _format_file_sections(files, list(diff_map))
    extra_parts: list[str] = []
    if review_plan:
        extra_parts.append("### Review Plan\n" + review_plan)
    if prior_findings:
        extra_parts.append(
            render_prompt(
                "reviewer_prior_findings",
                confirmed_findings=_format_prior_findings(prior_findings),
            )
        )
    extra_sections = "\n" + "\n\n".join(extra_parts) if extra_parts else ""
    prompt = render_prompt(
        "reviewer_user",
        other_changed_files=others,
        review_files=blocks,
        extra_sections=extra_sections,
    )
    return [
        {"role": "system", "content": load_prompt("reviewer_system")},
        {"role": "user", "content": prompt},
    ]


def review_registry(repo: GitRepo, diff_map: Mapping[str, FileDiff], collector: CommentCollector,
                    mcp_tools: MCPToolManager | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry, repo, diff_map, collector)
    if mcp_tools is not None:
        mcp_tools.register_tools(registry)
    return registry


async def review_file_group(
    llm: LLMClient,
    repo: GitRepo,
    files: list[FileDiff],
    diff_map: Mapping[str, FileDiff],
    settings: Settings,
    *,
    stats: RunStats | None = None,
    mcp_tools: MCPToolManager | None = None,
    review_plan: str = "",
    prior_findings: list[CandidateComment] | None = None,
) -> tuple[list[CandidateComment], RunStats]:
    collector = CommentCollector()
    registry = review_registry(repo, diff_map, collector, mcp_tools)
    stats = await run_agent_loop(
        llm,
        registry,
        review_messages(files, diff_map, review_plan=review_plan, prior_findings=prior_findings),
        settings,
        stats=stats,
    )
    return collector.comments, stats
