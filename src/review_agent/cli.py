"""Command-line local review adapter; all work is delegated to pipeline.review_local."""

import asyncio
import subprocess
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from review_agent.config import Settings, load_config
from review_agent.github import (
    GitHubClient,
    PublishResult,
    file_diffs_from_pull_files,
    publish_report,
)
from review_agent.pipeline import review_local
from review_agent.tracing.progress import live_progress

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.callback()
def main() -> None:
    """Read-only code review with deterministic finding locations."""


async def _review_pull_request(
    repository: str,
    number: int,
    workspace: Path,
    settings: Settings,
    dry_run: bool,
) -> PublishResult:
    if settings.github_token is None:
        raise RuntimeError("GITHUB_TOKEN is required for the github command")
    async with GitHubClient(settings.github_token, repository=repository) as client:
        pull = await client.get_pull(number)
        files = await client.list_pull_files(number)
        with live_progress():
            report = await review_local(workspace, pull.base_sha, pull.head_sha, settings=settings)
        return await publish_report(
            report,
            client=client,
            pr=pull,
            file_diffs=file_diffs_from_pull_files(files),
            dry_run=dry_run,
        )


@app.command()
def local(
    repo: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)] = Path("."),
    base: Annotated[str, typer.Option("--base")] = "HEAD",
    head: Annotated[str | None, typer.Option("--head")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out")] = None,
    max_tokens_budget: Annotated[int | None, typer.Option("--max-tokens-budget", min=1)] = None,
    max_rounds: Annotated[int | None, typer.Option("--max-rounds", min=1)] = None,
    no_critic: Annotated[bool, typer.Option("--no-critic")] = False,
    max_review_passes: Annotated[int | None, typer.Option("--max-review-passes", min=1)] = None,
    trace_dir: Annotated[Path | None, typer.Option("--trace-dir")] = None,
    no_trace: Annotated[bool, typer.Option("--no-trace")] = False,
) -> None:
    """Review tracked workspace changes, or compare base...head commits."""
    try:
        settings = load_config()
        if max_tokens_budget is not None:
            settings.max_tokens_budget = max_tokens_budget
        if max_rounds is not None:
            settings.max_rounds = max_rounds
        if no_critic:
            settings.enable_critic = False
        if max_review_passes is not None:
            settings.max_review_passes = max_review_passes
        if trace_dir is not None:
            settings.trace_dir = trace_dir
        if no_trace:
            settings.trace_enabled = False
        with live_progress():
            report = asyncio.run(review_local(repo, base, head, settings=settings))
        table = Table("Severity", "File / new lines", "Finding")
        for comment in report.comments:
            location = (
                f"{comment.path}:{comment.start_line}-{comment.end_line}"
                if comment.start_line
                else comment.path + " (unresolved)"
            )
            table.add_row(Text(comment.severity), Text(location), Text(comment.content))
        console.print(table)
        console.print(
            f"Findings: {len(report.comments)} | Skipped: {len(report.skipped_files)} | "
            f"Critic filtered: {report.stats.critic_filtered} | "
            f"Tokens: {report.stats.total_tokens} | Model calls: {report.stats.llm_calls} | "
            f"Seconds: {report.stats.duration_seconds:.2f}"
        )
        console.print(Text(f"Trace: {report.stats.trace_status}" + (f" | {report.stats.trace_path}" if report.stats.trace_path else "")))
        for skipped in report.skipped_files:
            console.print(Text(f"Skipped {skipped.path}: {skipped.reason}"))
        for dropped in report.dropped_comments:
            console.print(
                Text(
                    f"Critic dropped {dropped.comment.path}: {dropped.reason} — {dropped.reasoning}"
                )
            )
        for warning in report.stats.warnings:
            console.print(Text(f"Warning: {warning}", style="yellow"))
        for error in report.stats.errors:
            console.print(Text(error, style="yellow"))
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(
                report.model_dump_json(indent=2) + "\n", encoding="utf-8", errors="replace"
            )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    if report.stats.errors:
        raise typer.Exit(1)


@app.command()
def github(
    repo: Annotated[str, typer.Option("--repo", help="GitHub repository as owner/name")],
    pr: Annotated[int, typer.Option("--pr", min=1)],
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    workspace: Annotated[Path, typer.Option("--workspace", exists=True, file_okay=False)] = Path(
        "."
    ),
    max_tokens_budget: Annotated[int | None, typer.Option("--max-tokens-budget", min=1)] = None,
    max_rounds: Annotated[int | None, typer.Option("--max-rounds", min=1)] = None,
) -> None:
    """Review a GitHub pull request and publish inline comments."""
    try:
        settings = load_config()
        if max_tokens_budget is not None:
            settings.max_tokens_budget = max_tokens_budget
        if max_rounds is not None:
            settings.max_rounds = max_rounds
        result = asyncio.run(_review_pull_request(repo, pr, workspace, settings, dry_run))
        console.print(
            Text(
                f"Inline: {result.inline_posted}/{result.inline_candidates} | "
                f"Demoted: {result.demoted} | Duplicates skipped: "
                f"{result.skipped_duplicates} | Summary: {result.summary_action}"
            )
        )
        if dry_run:
            for preview in result.inline_previews:
                console.print(
                    Text(
                        f"--- {preview.path}:{preview.start_line}-{preview.end_line}",
                        style="cyan",
                    )
                )
                console.print(Text(preview.body))
        console.print(Text(result.summary_body))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        console.print(Text(str(exc), style="red"))
        raise typer.Exit(2) from None
    if result.errors:
        raise typer.Exit(1)


@app.command("mcp-serve")
def mcp_serve() -> None:
    """Expose read-only review tools to Codex via MCP stdio."""
    from review_agent.mcp.server import serve

    serve()


if __name__ == "__main__":
    app()
