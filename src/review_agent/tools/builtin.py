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
    end_line: Annotated[int, Field(ge=1)] = 300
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


def register_builtin_tools(
    registry: ToolRegistry,
    repo: GitRepo,
    diffs: Mapping[str, FileDiff],
    collector: CommentCollector,
) -> None:
    diff_map = {path.replace("\\", "/"): diff for path, diff in diffs.items()}

    def read(args: _ReadArgs) -> str:
        return repo.file_read(args.path, args.start_line, args.end_line, args.side)

    def search(args: _SearchArgs) -> list[dict[str, str | int]]:
        return (repo.code_search(args.query, args.path_prefix, args.side, args.mode)
                if args.mode != "literal" else repo.code_search(args.query, args.path_prefix, args.side))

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
            "Read old/new source: at most 300 lines, 2000 characters per line, 64 KiB.",
            _ReadArgs,
            read,
        ),
        (
            "code_search",
            "Search safe old/new source, at most 50 matches. mode=literal (default) matches plain text; mode=regex uses Git ERE, e.g. class .*Vertex. Invalid regex needs correction or mode=literal.",
            _SearchArgs,
            search,
        ),
        ("file_find", "Find safe old/new files by glob, at most 100 paths.", _FindArgs, find),
        (
            "file_read_diff",
            "Read a file's in-memory diff; sensitive and binary files are blocked.",
            _DiffArgs,
            read_diff,
        ),
        (
            "submit_comment",
            "Record candidate findings using existing_code; never provide line numbers.",
            _SubmitArgs,
            submit,
        ),
        ("task_done", "Finish this group's review with a short summary.", _DoneArgs, done),
    ]
    for name, description, parameters, handler in definitions:
        registry.register(name, description, parameters, handler, builtin=True)
