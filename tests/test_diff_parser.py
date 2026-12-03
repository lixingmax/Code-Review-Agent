"""Offline patches plus a real, disposable Git repository; no PR code is executed."""

import subprocess
from pathlib import Path

import pytest

from review_agent.diff.parser import parse_diff


def test_line_tracking_across_files_and_hunks() -> None:
    patch = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -2,3 +2,3 @@ function
 context
-old
+new
 tail
@@ -10 +10 @@
-again
+replacement
diff --git a/other.py b/other.py
--- a/other.py
+++ b/other.py
@@ -1 +1 @@
-before
+after
"""
    first, second = parse_diff(patch)
    assert (first.path, first.insertions, first.deletions) == ("app.py", 2, 2)
    assert [(line.type, line.old_line, line.new_line) for line in first.hunks[0].lines] == [
        ("context", 2, 2),
        ("removed", 3, None),
        ("added", None, 3),
        ("context", 4, 4),
    ]
    assert first.hunks[1].lines[-1].new_line == 10
    assert second.path == "other.py"
    assert first.raw_patch + second.raw_patch == patch


@pytest.mark.parametrize("crlf", [False, True])
def test_added_deleted_and_crlf(crlf: bool) -> None:
    patch = """diff --git a/new.py b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py
@@ -0,0 +1,2 @@
+first
+second
diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1 +0,0 @@
-gone
"""
    files = parse_diff(patch.replace("\n", "\r\n") if crlf else patch)
    assert (files[0].status, files[0].old_path) == ("added", None)
    assert (files[1].status, files[1].path) == ("deleted", "old.py")
    assert files[0].hunks[0].old_count == 0
    assert files[1].hunks[0].new_count == 0
    assert files[0].hunks[0].lines[-1].new_line == 2
    assert all("\r" not in file.raw_patch for file in files)


def test_header_like_source_is_consumed_as_code() -> None:
    patch = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -2,2 +2,4 @@
---i
---- old source
+++i
+--i
+--- fake header
++++ fake header
"""
    file = parse_diff(patch)[0]
    assert (file.insertions, file.deletions) == (4, 2)
    assert [line.content for line in file.hunks[0].lines] == [
        "--i",
        "--- old source",
        "++i",
        "--i",
        "--- fake header",
        "+++ fake header",
    ]
    assert file.path == "app.py"


@pytest.mark.parametrize(
    "path", ["space name.py", "dir/a b/file.py", "dir/ leading name.py", "dir b/C:/app.py"]
)
def test_unquoted_spaces(path: str) -> None:
    file = parse_diff(f"diff --git a/{path} b/{path}\nold mode 100644\nnew mode 100755\n")[0]
    assert file.path == path
    assert file.hunks == []


def test_rename_without_hunks() -> None:
    file = parse_diff("""diff --git a/old name.py b/new name.py
similarity index 100%
rename from old name.py
rename to new name.py
""")[0]
    assert (file.old_path, file.path, file.status) == ("old name.py", "new name.py", "renamed")


def test_c_quoted_utf8_tabs_and_backslashes() -> None:
    file = parse_diff(
        'diff --git "a/\\346\\265\\213.py" "b/\\346\\265\\213.py"\n'
        '--- "a/\\346\\265\\213.py"\n+++ "b/\\346\\265\\213.py"\n'
        "@@ -1 +1 @@\n-before\n+after\n"
    )[0]
    assert file.path == "测.py"
    tab = parse_diff('diff --git "a/a\\tb.py" "b/a\\tb.py"\n')[0]
    assert tab.path == "a\tb.py"


@pytest.mark.parametrize("marker", ["Binary files a/image b/image differ", "GIT binary patch"])
def test_binary_markers(marker: str) -> None:
    file = parse_diff(f"diff --git a/image b/image\n{marker}\n")[0]
    assert file.is_binary
    assert file.hunks == []


def test_no_newline_markers_do_not_change_counts() -> None:
    patch = r"""diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-old
\ No newline at end of file
+new
\ No newline at end of file"""
    file = parse_diff(patch)[0]
    assert (file.insertions, file.deletions) == (1, 1)
    assert file.raw_patch == patch


@pytest.mark.parametrize(
    "patch",
    [
        "diff --cc app.py\n",
        "@@ -1 +1 @@\n-old\n+new\n",
        "diff --git a/app.py b/app.py\n@@ -1,2 +1 @@\n-old\n+new\n",
        "diff --git a/app.py b/app.py\n@@ -0,0 +1 @@\n-old\n",
        "diff --git a/app.py b/app.py\n@@ -1 +1 @@\ninvalid\n",
        "diff --git a/app.py b/app.py\n@@ invalid @@\n",
        "diff --git a/../secret b/../secret\n",
        "diff --git a/app.py b/app.py\n+++ b/../secret\n",
    ],
)
def test_malformed_or_unsafe_patches_rejected(patch: str) -> None:
    with pytest.raises(ValueError):
        parse_diff(patch)


def test_empty_diff() -> None:
    assert parse_diff("") == []


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "core.quotePath=true",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Offline Test",
            "-c",
            "user.email=offline@example.invalid",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    ).stdout


def test_real_git_diff_with_rename_unicode_binary_and_new_files(tmp_path: Path) -> None:
    _git(tmp_path, "init", "--quiet")
    for path, content in {
        "app.py": "before\n",
        "deleted.py": "delete_me\n",
        "old name.py": "unique_rename_content\n",
        "汉 字.py": "before\n",
    }.items():
        (tmp_path / path).write_text(content, encoding="utf-8", errors="replace")
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "--quiet", "-m", "baseline")
    (tmp_path / "app.py").write_text("after\n", encoding="utf-8", errors="replace")
    (tmp_path / "汉 字.py").write_text("after\n", encoding="utf-8", errors="replace")
    (tmp_path / "added.py").write_text("added\n", encoding="utf-8", errors="replace")
    (tmp_path / "old name.py").rename(tmp_path / "new name.py")
    (tmp_path / "deleted.py").unlink()
    (tmp_path / "image.bin").write_bytes(b"\x00binary\xff")
    _git(tmp_path, "add", "--all")
    patch = _git(tmp_path, "diff", "--cached", "--no-ext-diff", "--no-textconv", "-M", "HEAD")
    files = {file.path: file for file in parse_diff(patch)}
    assert len(files) == 6
    assert files["new name.py"].status == "renamed"
    assert files["new name.py"].old_path == "old name.py"
    assert files["汉 字.py"].insertions == 1
    assert files["deleted.py"].status == "deleted"
    assert files["added.py"].status == "added"
    assert files["image.bin"].is_binary
