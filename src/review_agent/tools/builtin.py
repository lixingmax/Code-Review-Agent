"""Six validated tools. Comment submission records data in memory only."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from review_agent.models import CandidateComment, FileDiff, RepoPath
from review_agent.tools.git_ops import GitRepo, SearchMode, Side
from review_agent.tools.registry import ToolRegistry, bounded_text
from review_agent.tracing.context import emit


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _ReadArgs(_Args):
    path: RepoPath
    start_line: Annotated[int, Field(ge=1)] = 1
    end_line: Annotated[int, Field(ge=1)] = 200
    side: Side = "new"

    @model_validator(mode="after")
    def ordered_range(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be at least start_line")
        return self


class _SearchArgs(_Args):
    mode: SearchMode = "literal"
    query: str = Field(min_length=1, max_length=2000)
    path_prefix: RepoPath | None = None
    file_patterns: list[str] | None = Field(default=None, max_length=20)
    case_sensitive: bool = False
    side: Side = "new"


class _FindArgs(_Args):
    pattern: str = Field(min_length=1, max_length=512)
    side: Side = "new"


class _DiffArgs(_Args):
    path: RepoPath


class _SubmitArgs(_Args):
    comments: list[CandidateComment] = Field(min_length=1, max_length=100)


class _DoneArgs(_Args):
    summary: str = Field(min_length=1, max_length=4000)


@dataclass
class CommentCollector:
    comments: list[CandidateComment] = field(default_factory=list)
    done: bool = False
    summary: str = ""


def _format_search_results(matches: list[dict[str, str | int]]) -> str:
    if not matches:
        return "No matches found."
    grouped: dict[str, list[tuple[int, str]]] = {}
    for item in matches:
        grouped.setdefault(str(item["path"]), []).append((int(item["line"]), str(item["text"])))
    blocks = [
        f"File: {path}\n" + "\n".join(f"{line}|{text}" for line, text in rows)
        for path, rows in grouped.items()
    ]
    return bounded_text("\n\n".join(blocks))


def register_builtin_tools(
    registry: ToolRegistry,
    repo: GitRepo,
    diffs: Mapping[str, FileDiff],
    collector: CommentCollector,
) -> None:
    diff_map = {path.replace("\\", "/"): diff for path, diff in diffs.items()}

    def read(args: _ReadArgs) -> str:
        return repo.file_read_with_meta(args.path, args.start_line, args.end_line, args.side)

    def search(args: _SearchArgs) -> str:
        matches = repo.code_search(
            args.query,
            args.path_prefix,
            args.side,
            args.mode,
            case_sensitive=args.case_sensitive,
            file_patterns=args.file_patterns,
        )
        return _format_search_results(matches)

    def find(args: _FindArgs) -> list[str]:
        return repo.file_find(args.pattern, args.side)

    def read_diff(args: _DiffArgs) -> str:
        path = repo.check_path(args.path)
        diff = diff_map[path]
        repo.check_path(diff.path)
        if diff.old_path is not None:
            repo.check_path(diff.old_path)
        if diff.is_binary:
            raise PermissionError("binary diffs are not accessible")
        return bounded_text(diff.raw_patch)

    def submit(args: _SubmitArgs) -> dict[str, int]:
        for comment in args.comments:
            repo.check_path(comment.path)
        collector.comments.extend(comment.model_copy(deep=True) for comment in args.comments)
        for comment in args.comments:
            emit("finding.submitted", finding=comment.model_dump(), finding_id=comment.id)
        return {"accepted": len(args.comments)}

    def done(args: _DoneArgs) -> dict[str, bool]:
        collector.done, collector.summary = True, args.summary
        return {"done": True}

    definitions = [
        (
            "file_read",
            (
                "Read safe old/new source by line range (default 1-200, max 300 lines per call, "
                "64 KiB). Use diff hunk headers '@@ -x,y +m,n @@' to read focused windows "
                "(e.g. m-50 to m+n+50) instead of reading whole files."
            ),
            _ReadArgs,
            read,
        ),
        (
            "code_search",
            (
                "Search safe old/new source (at most 50 matches), returned grouped by file as "
                "'File: <path>\\n<line>|<text>'. Default is case-insensitive literal text "
                "(case_sensitive=false, mode=literal); set mode=regex for Git ERE "
                "(e.g. 'class .*Vertex' or 'get_result\\(|_get_result\\('). Use file_patterns "
                "to narrow or exclude paths (e.g. ['src/', ':(exclude)*test*'])."
            ),
            _SearchArgs,
            search,
        ),
        (
            "file_find",
            (
                "Find safe old/new files by case-insensitive filename keyword (e.g. 'vertex' or "
                "'graph/vertex') or glob pattern (e.g. '*_test.py'), at most 100 paths."
            ),
            _FindArgs,
            find,
        ),
        (
            "file_read_diff",
            "Read a file's in-memory diff; sensitive and binary files are blocked.",
            _DiffArgs,
            read_diff,
        ),
        (
            "submit_comment",
            (
                "Submit candidate findings immediately once verified. Quote exact consecutive "
                "code lines from the diff/file in existing_code so deterministic line matching "
                "can pinpoint the exact lines; never supply line numbers. Include concrete bugs, "
                "dead/ineffective logic, broken cleanup, missing imports, performance or security issues."
            ),
            _SubmitArgs,
            submit,
        ),
        (
            "task_done",
            (
                "Call this tool promptly to finish the review once every file in <review_files> "
                "has been checked and all confirmed findings have been submitted (or if none exist)."
            ),
            _DoneArgs,
            done,
        ),
    ]
    for name, description, parameters, handler in definitions:
        registry.register(name, description, parameters, handler, builtin=True)
