"""Shared data contracts; no Git operations, model calls or file reads here."""

from pathlib import PureWindowsPath
from typing import Annotated, Any, Literal, Self
from uuid import uuid4

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

Severity = Literal["critical", "high", "medium", "low"]
Category = Literal["bug", "security", "performance", "maintainability"]
ResolutionStage = Literal["hunk_new", "hunk_new_noblank", "full_file", "cross_file", "unresolved"]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]


def _repo_path(value: str) -> str:
    path = value.replace("\\", "/")
    if (
        not path.strip()
        or "\x00" in path
        or path.startswith("/")
        or PureWindowsPath(path).drive
        or ".." in path.split("/")
        or path in {".", "./"}
    ):
        raise ValueError("expected a non-empty, repository-relative path without '..'")
    return path


RepoPath = Annotated[str, AfterValidator(_repo_path)]


class DataModel(BaseModel):
    """Reject unknown fields, notably model-supplied line numbers on candidates."""

    model_config = ConfigDict(extra="forbid")


class DiffLine(DataModel):
    type: Literal["context", "added", "removed"]
    content: str
    old_line: PositiveInt | None = None
    new_line: PositiveInt | None = None

    @field_validator("content")
    @classmethod
    def strip_cr(cls, value: str) -> str:
        return value.rstrip("\r")

    @model_validator(mode="after")
    def validate_sides(self) -> Self:
        expected = {"context": (True, True), "added": (False, True), "removed": (True, False)}
        if (self.old_line is not None, self.new_line is not None) != expected[self.type]:
            raise ValueError("line numbers must match the diff line type")
        return self


class DiffHunk(DataModel):
    old_start: NonNegativeInt
    old_count: NonNegativeInt
    new_start: NonNegativeInt
    new_count: NonNegativeInt
    lines: list[DiffLine] = Field(default_factory=list)


class FileDiff(DataModel):
    path: RepoPath
    old_path: RepoPath | None = None
    status: Literal["added", "modified", "deleted", "renamed"]
    hunks: list[DiffHunk] = Field(default_factory=list)
    insertions: NonNegativeInt = 0
    deletions: NonNegativeInt = 0
    raw_patch: str = ""
    new_content: str | None = None
    is_binary: bool = False


class StaticFinding(DataModel):
    tool: Literal["ruff", "bandit"]
    path: RepoPath
    line: PositiveInt
    rule_id: str
    message: str
    severity: Severity


class CandidateComment(DataModel):
    """Reviewer output: quote real code, never ask the LLM for line numbers."""

    id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    path: RepoPath
    existing_code: str
    content: str
    suggestion_code: str | None = None
    severity: Severity
    category: Category
    evidence: str

    @field_validator("existing_code", "content", "evidence")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class ResolvedComment(CandidateComment):
    """Only the deterministic resolver may supply these location fields."""

    start_line: PositiveInt | None = None
    end_line: PositiveInt | None = None
    resolution_stage: ResolutionStage = "unresolved"
    suggestion_valid: bool = False

    @model_validator(mode="after")
    def validate_location(self) -> Self:
        if self.resolution_stage == "unresolved":
            if self.start_line is not None or self.end_line is not None:
                raise ValueError("unresolved comments must not carry line numbers")
        elif self.start_line is None or self.end_line is None or self.end_line < self.start_line:
            raise ValueError("resolved comments require an ordered start/end line range")
        if self.suggestion_valid and (
            self.suggestion_code is None or self.resolution_stage == "unresolved"
        ):
            raise ValueError("a valid suggestion requires replacement code and a resolved location")
        return self


class DroppedComment(DataModel):
    comment: ResolvedComment
    reason: Literal["code_not_found", "factually_contradicted", "nitpick_only"]
    reasoning: str = Field(min_length=1)


class SkippedFile(DataModel):
    path: RepoPath
    reason: str = Field(min_length=1)


class RunStats(DataModel):
    duration_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    llm_calls: NonNegativeInt = 0
    group_rounds: dict[str, NonNegativeInt] = Field(default_factory=dict)
    critic_filtered: NonNegativeInt = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    loop_stop_reason: Literal[
        "unknown",
        "task_done",
        "tool_round_limit",
        "budget_limit",
        "compression_limit",
        "empty_round_limit",
        "failed",
    ] = "unknown"
    pass_details: list[dict[str, Any]] = Field(default_factory=list)
    trace_status: Literal["disabled", "active", "complete", "failed"] = "disabled"
    trace_path: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ReviewReport(DataModel):
    comments: list[ResolvedComment] = Field(default_factory=list)
    dropped_comments: list[DroppedComment] = Field(default_factory=list)
    skipped_files: list[SkippedFile] = Field(default_factory=list)
    stats: RunStats = Field(default_factory=RunStats)
