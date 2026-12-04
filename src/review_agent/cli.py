"""Command-line local review adapter; all work is delegated to pipeline.review_local."""

import asyncio
import subprocess
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from review_agent.config import load_config
from review_agent.pipeline import review_local

app = typer.Typer(no_args_is_help=True)
console = Console()


@app.callback()
def main() -> None:
    """Read-only code review with deterministic finding locations."""


@app.command()
def local(
    repo: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False)] = Path("."),
    base: Annotated[str, typer.Option("--base")] = "HEAD",
    head: Annotated[str | None, typer.Option("--head")] = None,
    json_out: Annotated[Path | None, typer.Option("--json-out")] = None,
    max_tokens_budget: Annotated[int | None, typer.Option("--max-tokens-budget", min=1)] = None,
    max_rounds: Annotated[int | None, typer.Option("--max-rounds", min=1)] = None,
    no_critic: Annotated[bool, typer.Option("--no-critic")] = False,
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
        for skipped in report.skipped_files:
            console.print(Text(f"Skipped {skipped.path}: {skipped.reason}"))
        for dropped in report.dropped_comments:
            console.print(
                Text(
                    f"Critic dropped {dropped.comment.path}: {dropped.reason} — {dropped.reasoning}"
                )
            )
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


if __name__ == "__main__":
    app()
