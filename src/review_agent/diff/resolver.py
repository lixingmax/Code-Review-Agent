"""Deterministic quote-to-line matching and non-executing Python syntax checks."""

import ast
import builtins
import re
from pathlib import PurePosixPath
from textwrap import dedent

from review_agent.models import CandidateComment, FileDiff, ResolutionStage, ResolvedComment

Rows = list[tuple[int, str]]
Span = tuple[int, int]


def _lines(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.rstrip("\r") for line in lines]


def _queries(text: str) -> list[list[str]]:
    query = [line.lstrip() for line in _lines(text)]
    while query and not query[0]:
        query.pop(0)
    while query and not query[-1]:
        query.pop()
    variants = [query]
    # Parsed source already has no diff markers. Strip only the quote's optional
    # markers, and try literal code first so real unary +/- is preserved.
    stripped = [line[1:].lstrip() if line.startswith(("+", "-")) else line for line in query]
    if stripped != query and any(stripped):
        variants.append(stripped)
    return variants


def _hunk_rows(file: FileDiff) -> list[Rows]:
    return [
        [(line.new_line, line.content) for line in hunk.lines if line.new_line is not None]
        for hunk in file.hunks
    ]


def _full_rows(file: FileDiff) -> list[Rows]:
    if file.new_content is None:
        return []
    return [list(enumerate(_lines(file.new_content), start=1))]


def _matches(groups: list[Rows], query: list[str], *, no_blank: bool) -> set[Span]:
    needle = [line for line in query if line] if no_blank else query
    if not needle:
        return set()
    matches: set[Span] = set()
    for group in groups:
        rows = [(number, text.lstrip()) for number, text in group]
        if no_blank:
            rows = [(number, text) for number, text in rows if text]
        size = len(needle)
        for index in range(len(rows) - size + 1):
            window = rows[index : index + size]
            if [text for _, text in window] == needle:
                matches.add((window[0][0], window[-1][0]))
    return matches


def _align_suggestion(lines: list[str], start_line: int, suggestion_code: str) -> list[str]:
    indent = re.match(r"[ \t]*", lines[start_line - 1])
    assert indent is not None
    replacement = dedent(suggestion_code.replace("\r\n", "\n")).strip("\n")
    if not replacement.strip():
        return []  # An empty suggestion means deleting the selected lines.
    return [indent[0] + line if line.strip() else line for line in replacement.split("\n")]


def validate_python_suggestion(
    new_content: str,
    start_line: int,
    end_line: int,
    suggestion_code: str,
) -> bool:
    """Replace a range in memory, check syntax and reject newly introduced unbound names.

    The caller decides whether the target path is Python. False means the suggestion
    must remain plain text. Passing syntax checks is not evidence of correct behavior.
    """
    lines = _lines(new_content)
    if not (1 <= start_line <= end_line <= len(lines)):
        return False
    aligned = _align_suggestion(lines, start_line, suggestion_code)
    proposed = "\n".join(lines[: start_line - 1] + aligned + lines[end_line:])
    try:
        compile(proposed, "<suggestion>", "exec", dont_inherit=True)
        tree = ast.parse(proposed)
        bound = set(vars(builtins))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(node.name)
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                bound.update(
                    alias.asname
                    or (alias.name.split(".")[0] if isinstance(node, ast.Import) else alias.name)
                    for alias in node.names
                )
            elif (
                isinstance(node, ast.ExceptHandler)
                and node.name
                or isinstance(node, (ast.MatchAs, ast.MatchStar))
                and node.name
            ):
                bound.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                bound.add(node.rest)
        try:
            original = ast.parse("\n".join(lines))
            previous = {
                node.id
                for node in ast.walk(original)
                if isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and start_line <= node.lineno <= end_line
            }
        except SyntaxError:
            previous = set()
        introduced = {
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and start_line <= node.lineno < start_line + len(aligned)
        }
        return introduced <= bound | previous
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return False


def _resolved(
    candidate: CandidateComment,
    file: FileDiff,
    span: Span,
    stage: ResolutionStage,
) -> ResolvedComment:
    suggestion_valid = (
        PurePosixPath(file.path).suffix.casefold() == ".py"
        and file.new_content is not None
        and candidate.suggestion_code is not None
        and validate_python_suggestion(
            file.new_content, span[0], span[1], candidate.suggestion_code
        )
    )
    data = candidate.model_dump()
    data.update(
        path=file.path,
        start_line=span[0],
        end_line=span[1],
        resolution_stage=stage,
        suggestion_valid=suggestion_valid,
    )
    if suggestion_valid and file.new_content is not None and candidate.suggestion_code is not None:
        data["suggestion_code"] = "\n".join(
            _align_suggestion(_lines(file.new_content), span[0], candidate.suggestion_code)
        )
    return ResolvedComment(**data)


def _resolve_query(
    candidate: CandidateComment,
    files: list[FileDiff],
    query: list[str],
) -> ResolvedComment | None:
    """Return None only when no location matches, not when matches are ambiguous."""
    targets = [file for file in files if file.path == candidate.path]
    if len(targets) > 1:
        return ResolvedComment(**candidate.model_dump())
    if targets:
        target = targets[0]
        stages: list[tuple[ResolutionStage, list[Rows], bool]] = [
            ("hunk_new", _hunk_rows(target), False),
            ("hunk_new_noblank", _hunk_rows(target), True),
            ("full_file", _full_rows(target), False),
        ]
        for stage, groups, no_blank in stages:
            matches = _matches(groups, query, no_blank=no_blank)
            if len(matches) > 1:
                return ResolvedComment(**candidate.model_dump())
            if matches:
                return _resolved(candidate, target, next(iter(matches)), stage)
    # A misplaced path may be repaired only if exactly one global location matches.
    cross: dict[tuple[str, int, int], FileDiff] = {}
    for file in files:
        if file.path == candidate.path:
            continue
        groups = _full_rows(file) if file.new_content is not None else _hunk_rows(file)
        for no_blank in (False, True):
            for start, end in _matches(groups, query, no_blank=no_blank):
                cross[(file.path, start, end)] = file
    if len(cross) == 1:
        (_, start, end), file = next(iter(cross.items()))
        return _resolved(candidate, file, (start, end), "cross_file")
    return ResolvedComment(**candidate.model_dump()) if cross else None


def resolve_comment(candidate: CandidateComment, file_diffs: list[FileDiff]) -> ResolvedComment:
    """Try four ordered stages; repeat without optional diff markers only if needed.

    Literal quotes get a complete search first, so real unary +/- operators aren't
    mistaken for diff markers. Ambiguity stops the search. Cross-file matches use
    full contents when available and count identical locations only once.
    """
    files = [file for file in file_diffs if file.status != "deleted" and not file.is_binary]
    for query in _queries(candidate.existing_code):
        result = _resolve_query(candidate, files, query)
        if result is not None:
            return result
    return ResolvedComment(**candidate.model_dump())
