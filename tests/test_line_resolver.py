"""Offline resolver examples: exact locations, ambiguity and compilation without execution."""

from pathlib import Path

import pytest

from review_agent.diff.parser import parse_diff
from review_agent.diff.resolver import resolve_comment, validate_python_suggestion
from review_agent.models import CandidateComment, DiffHunk, DiffLine, FileDiff, ResolvedComment


@pytest.mark.parametrize(
    "prefix,suggestion,expected",
    [
        ("", "return functools.partial(value)", False),
        ("import functools\n", "return functools.partial(value)", True),
        ("import functools as ft\n", "return ft.partial(value)", True),
        ("import functools as ft\n", "return functools.partial(value)", False),
        ("from functools import partial as bind\n", "return bind(value)", True),
        ("import os.path\n", "return os.path.basename(value)", True),
        ("", "return len(value)", True),
        ("", "return value.name", True),
        ("", "saved = value\nreturn saved", True),
        ("", "return (saved := value) and saved", True),
        ("", "return [item for item in value]", True),
        ("", "with open(value) as stream:\n    return stream.read()", True),
        ("", "for item in value:\n    return item", True),
        ("", "try:\n    return value()\nexcept Exception as exc:\n    return str(exc)", True),
        ("def helper(value):\n    return value\n", "return helper(value)", True),
        ("class Box:\n    pass\n", "return Box()", True),
        ("async def helper(value):\n    return value\n", "return helper(value)", True),
        ("", "return missing(value)", False),
    ],
)
def test_suggestion_checks_new_name_bindings(prefix: str, suggestion: str, expected: bool) -> None:
    text = prefix + "def f(value):\n    return value\n"
    line = len(text.splitlines())
    assert validate_python_suggestion(text, line, line, suggestion) is expected


def test_suggestion_preserves_preexisting_unknown_loads_and_ignores_unrelated_ones() -> None:
    original = "outside = old_unknown()\ndef f(value):\n    return missing(value)\n"
    assert validate_python_suggestion(original, 3, 3, "return missing(value, 1)")
    assert not validate_python_suggestion(original, 3, 3, "return brand_new(value)")


@pytest.mark.parametrize("imported", [False, True])
def test_resolved_suggestion_flag_for_functools(imported: bool) -> None:
    text = ("import functools\n" if imported else "") + "def f(value):\n    return value\n"
    line = len(text.splitlines())
    file = _file(["    return value"], start=line, content=text)
    result = resolve_comment(
        _candidate("return value", suggestion="return functools.partial(value)"), [file]
    )
    assert result.start_line == line and result.suggestion_valid is imported


def _candidate(code: str, path: str = "app.py", suggestion: str | None = None) -> CandidateComment:
    return CandidateComment(
        path=path,
        existing_code=code,
        content="Potential bug",
        severity="high",
        category="bug",
        evidence="Offline fixture",
        suggestion_code=suggestion,
    )


def _file(
    lines: list[str],
    *,
    path: str = "app.py",
    start: int = 1,
    content: str | None = None,
) -> FileDiff:
    hunk = DiffHunk(
        old_start=0,
        old_count=0,
        new_start=start,
        new_count=len(lines),
        lines=[
            DiffLine(type="added", content=text, new_line=start + index)
            for index, text in enumerate(lines)
        ],
    )
    return FileDiff(path=path, status="modified", hunks=[hunk], new_content=content)


@pytest.mark.parametrize(
    "quote",
    [
        "return value.name",
        "    return value.name\r\n",
        "+    return value.name",
        "-return value.name",
    ],
)
def test_level_one_ignores_indent_crlf_and_optional_diff_marker(quote: str) -> None:
    result = resolve_comment(_candidate(quote), [_file(["    return value.name"], start=9)])
    assert (result.start_line, result.end_line, result.resolution_stage) == (9, 9, "hunk_new")


def test_level_two_maps_back_to_original_lines_with_blank_gaps() -> None:
    result = resolve_comment(
        _candidate("first()\nsecond()"), [_file(["    first()", "", "    second()"], start=5)]
    )
    assert (result.start_line, result.end_line, result.resolution_stage) == (
        5,
        7,
        "hunk_new_noblank",
    )


def test_full_file_matches_outside_diff_and_across_hunks() -> None:
    file = _file(["middle()"], start=2, content="first()\nmiddle()\nlast()\n")
    other = _file(["last()"], start=3)
    file.hunks.extend(other.hunks)
    result = resolve_comment(_candidate("first()\nmiddle()\nlast()"), [file])
    assert (result.start_line, result.end_line, result.resolution_stage) == (1, 3, "full_file")


def test_level_four_corrects_wrong_filename_and_deduplicates_hunk_and_full_file() -> None:
    file = _file(["return value.name"], path="actual.py", content="return value.name\n")
    candidate = _candidate("return value.name", path="wrong.py")
    result = resolve_comment(candidate, [file])
    assert (result.path, result.start_line, result.resolution_stage) == (
        "actual.py",
        1,
        "cross_file",
    )
    assert candidate.path == "wrong.py"


@pytest.mark.parametrize(
    "files",
    [
        [_file(["same()", "same()"], path="actual.py")],
        [_file(["same()"], path="one.py"), _file(["same()"], path="two.py")],
        [_file(["same()"], path="actual.py", content="same()\nother()\nsame()\n")],
    ],
)
def test_cross_file_requires_global_uniqueness(files: list[FileDiff]) -> None:
    result = resolve_comment(_candidate("same()", path="wrong.py"), files)
    assert result.resolution_stage == "unresolved"
    assert result.start_line is None and result.end_line is None
    assert result.path == "wrong.py"


@pytest.mark.parametrize(
    "file",
    [
        _file(["same()", "same()"]),
        _file(["first()", "", "second()", "first()", "", "second()"]),
        _file([], content="same()\nsame()\n"),
    ],
)
def test_target_ambiguity_never_falls_through_to_another_file(file: FileDiff) -> None:
    code = "first()\nsecond()" if len(file.hunks[0].lines) == 6 else "same()"
    result = resolve_comment(_candidate(code), [file, _file([code], path="other.py")])
    assert result.resolution_stage == "unresolved"


def test_deleted_old_lines_are_never_matched_as_new_code() -> None:
    file = parse_diff("diff --git a/app.py b/app.py\n@@ -1 +1 @@\n-old()\n+new()\n")[0]
    assert resolve_comment(_candidate("old()"), [file]).resolution_stage == "unresolved"
    assert resolve_comment(_candidate("new()"), [file]).start_line == 1


def test_adjacent_hunks_are_not_accidentally_joined() -> None:
    file = _file(["first()"], start=1)
    file.hunks.extend(_file(["second()"], start=8).hunks)
    assert resolve_comment(_candidate("first()\nsecond()"), [file]).resolution_stage == "unresolved"


@pytest.mark.parametrize("expression", ["+value", "-value"])
def test_real_unary_operators_prefer_literal_source(expression: str) -> None:
    result = resolve_comment(_candidate(expression), [_file(["value", expression])])
    assert result.start_line == 2


@pytest.mark.parametrize(
    "file,quote,expected",
    [
        (_file(["value"], content="value\nother()\n-value\n"), "-value", (3, 3, "full_file")),
        (
            _file(["value", "next()", "-value", "", "next()"]),
            "-value\nnext()",
            (3, 5, "hunk_new_noblank"),
        ),
    ],
)
def test_real_operators_win_over_marker_stripping_across_stages(
    file: FileDiff,
    quote: str,
    expected: tuple[int, int, str],
) -> None:
    result = resolve_comment(_candidate(quote), [file])
    assert (result.start_line, result.end_line, result.resolution_stage) == expected


def test_literal_match_has_priority_over_blank_tolerant_match() -> None:
    result = resolve_comment(
        _candidate("one()\ntwo()"), [_file(["one()", "two()", "one()", "", "two()"])]
    )
    assert (result.start_line, result.end_line, result.resolution_stage) == (1, 2, "hunk_new")


@pytest.mark.parametrize("kind", ["deleted", "binary"])
def test_deleted_and_binary_files_cannot_supply_new_side_matches(kind: str) -> None:
    file = _file(["same()"], content="same()\n")
    if kind == "deleted":
        file.status = "deleted"
    else:
        file.is_binary = True
    assert resolve_comment(_candidate("same()"), [file]).resolution_stage == "unresolved"


def test_no_match_and_empty_file_list() -> None:
    candidate = _candidate("missing()")
    assert resolve_comment(candidate, []).resolution_stage == "unresolved"
    assert resolve_comment(candidate, [_file(["different()"])]).start_line is None


@pytest.mark.parametrize(
    "source,start,end,suggestion,expected",
    [
        ("def f():\n    return 1\n", 2, 2, "return 2", True),
        ("def f():\n    return 1\n", 2, 2, "    if True:\n        return 2", True),
        ("def f():\n\treturn 1\n", 2, 2, "return 2", True),
        ("def f():\r\n    return 1\r\n", 2, 2, "return 2\r\n", True),
        ("value = 1\nextra = 2\n", 2, 2, "", True),
        ("def f():\n    return 1\n", 2, 2, "", False),
        ("value = 1\n", 1, 1, "if True", False),
        ("value = 1\n", 1, 1, "return 2", False),
        ("value = 1\n", 1, 1, "x = '\x00'", False),
        ("value = 1\n", 0, 1, "value = 2", False),
        ("value = 1\n", 2, 1, "value = 2", False),
        ("value = 1\n", 1, 2, "value = 2", False),
        ("", 1, 1, "value = 2", False),
    ],
)
def test_syntax_validation_and_indentation(
    source: str,
    start: int,
    end: int,
    suggestion: str,
    expected: bool,
) -> None:
    assert validate_python_suggestion(source, start, end, suggestion) is expected


def test_suggestions_are_compiled_but_never_executed(tmp_path: Path) -> None:
    sentinel = tmp_path / "must_not_exist.txt"
    suggestion = f"open({str(sentinel)!r}, 'w').write('executed')\nraise RuntimeError('no')"
    assert validate_python_suggestion("value = 1\n", 1, 1, suggestion)
    assert not sentinel.exists()


def test_excessively_deep_expression_is_rejected_without_crashing() -> None:
    suggestion = "value = " + "1 + " * 10000 + "1"
    assert not validate_python_suggestion("value = 1\n", 1, 1, suggestion)


@pytest.mark.parametrize(
    "path,content,suggestion,expected",
    [
        ("app.py", "value = 1\n", "value = 2", True),
        ("app.py", "value = 1\n", "if True", False),
        ("app.py", None, "value = 2", False),
        ("app.js", "value = 1\n", "value = 2", False),
        ("app.py", "value = 1\n", None, False),
    ],
)
def test_resolver_checks_only_python_suggestions_with_full_source(
    path: str,
    content: str | None,
    suggestion: str | None,
    expected: bool,
) -> None:
    candidate = _candidate("value = 1", path=path, suggestion=suggestion)
    result = resolve_comment(candidate, [_file(["value = 1"], path=path, content=content)])
    assert result.suggestion_valid is expected
    assert result.suggestion_code == suggestion
    assert ResolvedComment.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    "source,quote,suggestion",
    [
        ("def f():\n    return 1\n", "return 1", "return 2"),
        ("def f():\n    return 1\n", "return 1", "if True:\n    return 2"),
        ("def f():\n\treturn 1\n", "return 1", "return 2"),
        ("keep = 1\nremove = 2\n", "remove = 2", ""),
    ],
)
def test_cross_file_suggestion_uses_corrected_file_and_is_usable_verbatim(
    source: str,
    quote: str,
    suggestion: str,
) -> None:
    file = _file([quote], path="actual.py", start=2, content=source)
    candidate = _candidate(quote, path="wrong.js", suggestion=suggestion)
    result = resolve_comment(candidate, [file])
    assert result.path == "actual.py" and result.start_line == 2 and result.suggestion_valid
    assert result.suggestion_code is not None
    replacement = result.suggestion_code.split("\n") if result.suggestion_code else []
    proposed = "\n".join(source.splitlines()[:1] + replacement)
    compile(proposed, "<returned suggestion>", "exec")
    assert candidate.suggestion_code == suggestion and file.new_content == source
