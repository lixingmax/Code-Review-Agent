"""Safety precedence, rename sides and bounded, internally consistent truncation."""

import subprocess
from pathlib import Path

import pytest

from review_agent.config import FilterConfig
from review_agent.diff.filter import filter_diffs
from review_agent.diff.parser import parse_diff
from review_agent.models import FileDiff


def _file(path: str, **changes: object) -> FileDiff:
    return FileDiff(path=path, status="modified", **changes)


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".env.production",
        ".env.example.secret",
        "config/.ENV",
        ".env/credentials.txt",
        "id_rsa",
        ".ssh/id_ed25519",
        "id_dsa",
        "id_ecdsa",
        "cert.pem",
        "cert.PEM",
        ".netrc",
        "config/_netrc",
        "private.key",
        "client.pfx",
        ".aws/credentials",
        ".npmrc",
        ".pypirc",
        "config/.env.",
    ],
)
def test_secrets_are_blocked_even_with_include(path: str) -> None:
    kept, skipped = filter_diffs([_file(path)], FilterConfig(include=["*"]))
    assert kept == []
    assert skipped[0].reason == "sensitive_path"


@pytest.mark.parametrize(
    "path",
    [
        ".env.example",
        ".env.sample",
        ".env.template",
        "config/.env.production.example",
        "src/app.py",
        ".ssh/id_rsa.pub",
    ],
)
def test_templates_and_regular_files_allowed(path: str) -> None:
    kept, skipped = filter_diffs([_file(path)])
    assert [file.path for file in kept] == [path]
    assert skipped == []


@pytest.mark.parametrize("old,new", [(".env", "app.py"), ("app.py", ".env")])
def test_both_rename_paths_are_checked(old: str, new: str) -> None:
    renamed = FileDiff(path=new, old_path=old, status="renamed")
    kept, skipped = filter_diffs([renamed], FilterConfig(include=["*"]))
    assert not kept
    assert skipped[0].reason == "sensitive_path"


def test_binary_then_secret_then_user_exclude_precedence() -> None:
    files = [_file(".env.gz"), _file(".env"), _file("app.py")]
    kept, skipped = filter_diffs(files, FilterConfig(include=["*"], exclude=["*"]))
    assert not kept
    assert [file.reason for file in skipped] == ["binary_file", "sensitive_path", "user_excluded"]


@pytest.mark.parametrize(
    "path,binary", [("data", True), ("image.png", False), ("archive.zip", False)]
)
def test_binary_flags_and_extensions(path: str, binary: bool) -> None:
    kept, skipped = filter_diffs([_file(path, is_binary=binary)])
    assert not kept and skipped[0].reason == "binary_file"


@pytest.mark.parametrize(
    "path",
    [
        "package-lock.json",
        "uv.lock",
        "yarn.lock",
        "Cargo.lock",
        "go.sum",
        "poetry.lock",
        "nested/pnpm-lock.yaml",
        "Pipfile.lock",
        "npm-shrinkwrap.json",
    ],
)
def test_lockfiles_filtered(path: str) -> None:
    kept, skipped = filter_diffs([_file(path)])
    assert not kept and skipped[0].reason == "lockfile"


@pytest.mark.parametrize(
    "path",
    [
        "app.min.js",
        "app.min.css",
        "bundle.js.map",
        "node_modules/lib/index.js",
        "dist/app.js",
        "build/output.py",
        "proto/service_pb2.py",
        "app.generated.ts",
    ],
)
def test_generated_files_filtered(path: str) -> None:
    kept, skipped = filter_diffs([_file(path)])
    assert not kept and skipped[0].reason == "generated_file"


def test_include_selects_and_exclude_wins_with_windows_globs() -> None:
    files = [_file("app.py"), _file("src/keep.py"), _file("src/skip.py"), _file("readme.md")]
    kept, skipped = filter_diffs(files, FilterConfig(include=["**/*.py"], exclude=["src\\skip.py"]))
    assert [file.path for file in kept] == ["app.py", "src/keep.py"]
    assert [file.reason for file in skipped] == ["user_excluded", "not_included"]


def test_exclude_also_checks_old_path() -> None:
    file = FileDiff(path="src/new.py", old_path="vendor/old.py", status="renamed")
    kept, skipped = filter_diffs([file], FilterConfig(exclude=["vendor/**"]))
    assert not kept and skipped[0].reason == "user_excluded"


def _large_file() -> FileDiff:
    body = "".join(f"+line_{index} = {index}\n" for index in range(60))
    file = parse_diff(
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -0,0 +1,60 @@\n" + body
    )[0]
    file.new_content = "original full content must not survive truncation"
    return file


@pytest.mark.parametrize("limit", [1, 80, 120, 250, 500])
def test_truncation_is_bounded_and_round_trips(limit: int) -> None:
    original = _large_file()
    before = original.model_dump()
    kept, skipped = filter_diffs([original], FilterConfig(max_diff_chars=limit))
    assert original.model_dump() == before
    assert len(skipped) == 1
    if not kept:
        assert skipped[0].reason == "diff_too_large"
    else:
        shortened = kept[0]
        assert skipped[0].reason == "diff_truncated"
        assert len(shortened.raw_patch) <= limit
        assert shortened.new_content is None
        reparsed = parse_diff(shortened.raw_patch)[0]
        assert reparsed.hunks == shortened.hunks
        assert reparsed.insertions == shortened.insertions < original.insertions


def test_truncation_preserves_multiple_hunks_and_removed_line_counts() -> None:
    body = "".join(f"+more_{index}\n" for index in range(20))
    patch = (
        "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
        "@@ -1 +1 @@\n-old\n+new\n@@ -10,0 +10,20 @@\n" + body
    )
    file = parse_diff(patch)[0]
    kept, skipped = filter_diffs([file], FilterConfig(max_diff_chars=160))
    assert skipped[0].reason == "diff_truncated"
    assert len(kept[0].hunks) == 2
    assert kept[0].deletions == 1
    assert parse_diff(kept[0].raw_patch)[0].hunks == kept[0].hunks


def test_oversized_metadata_without_hunks_is_skipped() -> None:
    file = _file("app.py", raw_patch="x" * 100)
    kept, skipped = filter_diffs([file], FilterConfig(max_diff_chars=10))
    assert not kept and skipped[0].reason == "diff_too_large"


@pytest.mark.parametrize(
    "source,hunk,first_line,expected_header,expected",
    [
        (
            "old1\nold2\nold3\n",
            "@@ -1,3 +1,4 @@\n+inserted\n old1\n old2\n old3\n",
            "+inserted\n",
            "@@ -0,0 +1,1 @@\n",
            "inserted\nold1\nold2\nold3\n",
        ),
        (
            "removed\nkeep\n",
            "@@ -1,2 +1 @@\n-removed\n keep\n",
            "-removed\n",
            "@@ -1,1 +0,0 @@\n",
            "keep\n",
        ),
    ],
)
def test_zero_count_truncations_apply_at_the_correct_line(
    tmp_path: Path,
    source: str,
    hunk: str,
    first_line: str,
    expected_header: str,
    expected: str,
) -> None:
    prefix = "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
    limit = len(prefix + expected_header + first_line)
    kept, _ = filter_diffs(parse_diff(prefix + hunk), FilterConfig(max_diff_chars=limit))
    assert kept[0].raw_patch == prefix + expected_header + first_line
    (tmp_path / "app.py").write_text(source, encoding="utf-8", errors="replace")
    subprocess.run(
        ["git", "init", "--quiet"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    subprocess.run(
        ["git", "apply", "--unidiff-zero", "-"],
        input=kept[0].raw_patch,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    assert (tmp_path / "app.py").read_text(encoding="utf-8", errors="replace") == expected


def test_small_patches_and_empty_input() -> None:
    file = _file("app.py", raw_patch="small")
    assert filter_diffs([file], FilterConfig(max_diff_chars=5)) == ([file], [])
    assert filter_diffs([]) == ([], [])


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "readme",
        "benchmarks/README.md",
        "CHANGELOG.MD",
        "docs/guide.md",
        "docs/api.rst",
        "docs/conf.py",
        "doc/notes.txt",
    ],
)
def test_doc_files_filtered_by_default_and_opt_in_allowed(path: str) -> None:
    kept, skipped = filter_diffs([_file(path)])
    assert not kept and skipped[0].reason == "doc_file"
    kept_opt_in, skipped_opt_in = filter_diffs([_file(path)], FilterConfig(skip_docs=False))
    assert [file.path for file in kept_opt_in] == [path] and not skipped_opt_in


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_browser.py",
        "tests/conftest.py",
        "tests/v1/core/test_prefix_caching.py",
        "src/test_auth.py",
        "src/auth_test.py",
        "pkg/service_test.go",
        "web/app.test.tsx",
        "web/app.spec.ts",
        "web/__tests__/helper.ts",
        "src/FooTest.java",
        "spec/foo_spec.rb",
    ],
)
def test_test_files_filtered_by_default_and_opt_in_allowed(path: str) -> None:
    kept, skipped = filter_diffs([_file(path)])
    assert not kept and skipped[0].reason == "test_file"
    kept_opt_in, skipped_opt_in = filter_diffs([_file(path)], FilterConfig(skip_tests=False))
    assert [file.path for file in kept_opt_in] == [path] and not skipped_opt_in


def test_secrets_override_doc_and_test_filters_and_include_keeps_default_skip() -> None:
    files = [
        _file("tests/.env"),
        _file("docs/private.pem"),
        FileDiff(path="docs/README.md", old_path=".env", status="renamed"),
        FileDiff(path="src/promoted.py", old_path="docs/draft.md", status="renamed"),
        _file("tests/test_app.py"),
    ]
    kept, skipped = filter_diffs(files, FilterConfig(include=["**/*.py", "docs/**", "tests/**"]))
    assert [file.path for file in kept] == ["src/promoted.py"]
    assert [(s.path, s.reason) for s in skipped] == [
        ("tests/.env", "sensitive_path"),
        ("docs/private.pem", "sensitive_path"),
        ("docs/README.md", "sensitive_path"),
        ("tests/test_app.py", "test_file"),
    ]
