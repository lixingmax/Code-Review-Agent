"""All Git writes belong to disposable fixtures; tools only inspect their contents."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from review_agent.diff.parser import parse_diff
from review_agent.models import FileDiff
from review_agent.tools import git_ops
from review_agent.tools.builtin import CommentCollector, register_builtin_tools
from review_agent.tools.git_ops import GitRepo
from review_agent.tools.registry import CORE_TOOL_NAMES, ToolRegistry


def _git(path: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Offline Test",
            "-c",
            "user.email=offline@example.invalid",
            *args,
        ],
        cwd=path,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.strip()


def _write(root: Path, path: str, content: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", errors="replace")


@pytest.fixture
def history(tmp_path: Path) -> tuple[Path, str, str]:
    _git(tmp_path, "init", "--quiet")
    for name, text in {
        "app.py": "def greet():\n    return 'old'\n",
        "caller.py": "greet()\n",
        "space name.py": "unique_old_file\n",
        "中文.py": "version = 1\n",
        ".env": "SECRET_SENTINEL\n",
        ".env.example": "EXAMPLE_SENTINEL\n",
        "cert.pem": "SECRET_SENTINEL\n",
        "src/inner.py": "greet()\n",
    }.items():
        _write(tmp_path, name, text)
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "--quiet", "-m", "old")
    old = _git(tmp_path, "show", "--no-patch", "--format=%H", "HEAD")
    _write(tmp_path, "app.py", "def greet(name):\n    return 'new'\n")
    _write(tmp_path, "中文.py", "version = 2\n")
    (tmp_path / "space name.py").rename(tmp_path / "renamed space.py")
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "--quiet", "-m", "new")
    new = _git(tmp_path, "show", "--no-patch", "--format=%H", "HEAD")
    _write(tmp_path, "app.py", "def greet(name):\n    return 'workspace'\n")
    _write(tmp_path, "untracked.py", "UNTRACKED_MARKER\n")
    return tmp_path, old, new


def _builtins(history: tuple[Path, str, str]) -> tuple[ToolRegistry, CommentCollector]:
    root, old, new = history
    repo = GitRepo(root, old, new)
    diffs = {diff.path: diff for diff in parse_diff(repo.get_diff())}
    registry, collector = ToolRegistry(), CommentCollector()
    register_builtin_tools(registry, repo, diffs, collector)
    return registry, collector


def test_commit_objects_old_new_and_pinned_refs(history: tuple[Path, str, str]) -> None:
    root, old, new = history
    repo = GitRepo(root, old, "HEAD")
    assert "'old'" in repo.file_read("app.py", 1, 3, "old")
    assert "'new'" in repo.file_read("app.py", 1, 3, "new")
    assert "version = 2" in repo.file_read("中文.py")
    assert "unique_old_file" in repo.file_read("space name.py", side="old")
    _git(root, "add", "app.py")
    _git(root, "commit", "--quiet", "-m", "advance HEAD")
    assert repo.head_ref == new
    assert "'new'" in repo.file_read("app.py")


def test_workspace_reads_and_diff(history: tuple[Path, str, str]) -> None:
    root, _, new = history
    repo = GitRepo(root, new)
    assert "'workspace'" in repo.file_read("app.py")
    assert "'new'" in repo.file_read("app.py", side="old")
    assert repo.file_read("untracked.py", 1, 1) == "1: UNTRACKED_MARKER"
    assert "workspace" in repo.get_diff()
    assert repo.file_find("untracked*") == ["untracked.py"]
    assert repo.code_search("UNTRACKED_MARKER")[0]["path"] == "untracked.py"


def test_diff_rename_search_and_globs(history: tuple[Path, str, str]) -> None:
    root, old, new = history
    repo = GitRepo(root, old, new)
    diffs = {file.path: file for file in parse_diff(repo.get_diff())}
    assert diffs["renamed space.py"].status == "renamed"
    assert diffs["app.py"].insertions == 2
    assert repo.file_find("*space.py") == ["renamed space.py"]
    assert repo.file_find("space*") == []
    assert repo.file_find("space*", "old") == ["space name.py"]
    assert repo.code_search("greet()", "src") == [
        {"path": "src/inner.py", "line": 1, "text": "greet()"}
    ]
    assert repo.code_search("greet()", "app.py", "new") == []
    assert repo.code_search("greet()", "app.py", "old")[0]["line"] == 1
    assert repo.code_search("missing literal") == []


@pytest.mark.parametrize(
    "path",
    [
        "../outside",
        "src\\..\\outside",
        "/etc/passwd",
        "C:\\file",
        "file.py:stream",
        ".git/config",
        ".env",
        "cert.pem",
        ".env.",
    ],
)
def test_bad_paths_rejected(history: tuple[Path, str, str], path: str) -> None:
    root, old, new = history
    for repo in (GitRepo(root, old, new), GitRepo(root, new)):
        with pytest.raises((ValueError, PermissionError)):
            repo.file_read(path)


def test_search_and_find_never_return_sensitive_content(history: tuple[Path, str, str]) -> None:
    root, old, new = history
    for repo in (GitRepo(root, old, new), GitRepo(root, new)):
        assert repo.code_search("SECRET_SENTINEL") == []
        assert ".env" not in repo.file_find("*")
        assert "cert.pem" not in repo.file_find("*")
        assert "EXAMPLE_SENTINEL" in repo.file_read(".env.example")


@pytest.mark.parametrize("target_kind", ["outside", "secret"])
def test_resolved_workspace_targets_checked(
    history: tuple[Path, str, str],
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    root, _, new = history
    repo = GitRepo(root, new)
    outside = root.parent / "outside-secret.txt"
    outside.write_text("OUTSIDE", encoding="utf-8", errors="replace")
    target = outside if target_kind == "outside" else root / ".env"
    alias = root / "alias.py"
    try:
        alias.symlink_to(target)
    except OSError:
        # Windows may not grant symlink creation; still exercise the resolved-path boundary.
        original = Path.resolve
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, *a, **kw: target if self == alias else original(self, *a, **kw),
        )
    with pytest.raises(PermissionError):
        repo.file_read("alias.py")


def test_object_symlinks_are_not_followed(history: tuple[Path, str, str]) -> None:
    root, _, _ = history
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=root,
        input=".env",
        capture_output=True,
        check=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.strip()
    _git(root, "update-index", "--add", "--cacheinfo", f"120000,{blob},alias.py")
    _git(root, "commit", "--quiet", "-m", "symlink object")
    repo = GitRepo(root, "HEAD", "HEAD")
    assert "alias.py" not in repo.file_find("*")
    with pytest.raises(FileNotFoundError):
        repo.file_read("alias.py")


@pytest.mark.parametrize("ref", ["--help", "HEAD:app.py", "HEAD;whoami", ""])
def test_invalid_refs(history: tuple[Path, str, str], ref: str) -> None:
    with pytest.raises(ValueError):
        GitRepo(history[0], ref)


def test_read_limits_search_limits_and_utf8(history: tuple[Path, str, str]) -> None:
    root, _, new = history
    repo = GitRepo(root, new)
    _write(root, "long.py", ("汉" * 3000 + "\n") * 400)
    text = repo.file_read("long.py", 1, 1000)
    assert len(text.encode("utf-8")) <= 64 * 1024
    assert len(text.splitlines()) <= 301
    assert "[truncated]" in text
    _write(root, "short.py", "line\n" * 400)
    assert len(repo.file_read("short.py", 1, 1000).splitlines()) == 300
    assert len(repo.file_read("long.py", 1, 1).removeprefix("1: ")) == 2000
    assert len(repo.code_search("line", "short.py")) == 50
    (root / "invalid.py").write_bytes(b"value = '\xff'\r\n")
    assert "\ufffd" in repo.file_read("invalid.py")


def test_find_is_capped_at_100(history: tuple[Path, str, str]) -> None:
    root, _, new = history
    for index in range(120):
        _write(root, f"many/{index:03}.py", "value = 1\n")
    assert len(GitRepo(root, new).file_find("many/*.py")) == 100


def test_empty_file_has_no_phantom_line_and_object_search_is_capped(
    history: tuple[Path, str, str],
) -> None:
    root, _, new = history
    _write(root, "empty.py", "")
    assert GitRepo(root, new).file_read("empty.py") == ""
    _write(root, "repeat.py", "match\n" * 100)
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "-m", "many matches")
    matches = GitRepo(root, new, "HEAD").code_search("match", "repeat.py")
    assert len(matches) == 50 and matches[-1]["line"] == 50


def test_binary_source_is_not_returned(history: tuple[Path, str, str]) -> None:
    root, _, new = history
    (root / "binary.dat").write_bytes(b"\0BINARY_MARKER")
    repo = GitRepo(root, new)
    with pytest.raises(ValueError, match="binary"):
        repo.file_read("binary.dat")
    assert repo.code_search("BINARY_MARKER", "binary.dat") == []


@pytest.mark.parametrize(
    "key,value",
    [
        ("color.grep", "always"),
        ("grep.column", "true"),
        ("grep.heading", "true"),
    ],
)
def test_repository_format_configuration_does_not_break_search(
    history: tuple[Path, str, str],
    key: str,
    value: str,
) -> None:
    root, old, new = history
    _git(root, "config", key, value)
    result = GitRepo(root, old, new).code_search("greet()", "caller.py")
    assert result == [{"path": "caller.py", "line": 1, "text": "greet()"}]


def test_fsmonitor_hook_is_not_executed(history: tuple[Path, str, str]) -> None:
    root, _, new = history
    marker = root / "must-not-be-created"
    watcher = root / "watcher.py"
    watcher.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
        errors="replace",
    )
    _git(
        root,
        "config",
        "core.fsmonitor",
        f'"{Path(sys.executable).as_posix()}" "{watcher.as_posix()}"',
    )
    assert "workspace" in GitRepo(root, new).get_diff()
    assert not marker.exists()


def test_nonregular_workspace_files_are_not_opened(
    history: tuple[Path, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _, new = history
    repo = GitRepo(root, new)
    with pytest.raises(ValueError, match="regular"):
        repo.file_read("src")
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: path != root / "app.py" and original(path))
    with pytest.raises(ValueError, match="regular"):
        repo.file_read("app.py")
    assert repo.code_search("greet", "app.py") == []


def test_search_batches_safe_paths_instead_of_spawning_per_file(
    history: tuple[Path, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _, new = history
    for index in range(200):
        _write(root, f"many/{index:03}.py", "nothing = 1\n")
    _write(root, "many/zzlast.py", "LATE_UNIQUE_NEEDLE\n")
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "-m", "many files")
    repo = GitRepo(root, new, "HEAD")
    original = subprocess.run
    grep_calls: list[list[str]] = []

    def observed(args: list[str], **kwargs: Any) -> Any:
        if "grep" in args:
            assert 0 < kwargs["timeout"] <= 10
            grep_calls.append(args)
        return original(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", observed)
    assert repo.code_search("LATE_UNIQUE_NEEDLE", "many") == [
        {"path": "many/zzlast.py", "line": 1, "text": "LATE_UNIQUE_NEEDLE"}
    ]
    assert 1 <= len(grep_calls) <= 3
    assert all(":(literal).env" not in call for call in grep_calls)


def test_search_deadline_includes_file_listing(
    history: tuple[Path, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, old, new = history
    repo = GitRepo(root, old, new)
    clock = {"now": 0.0}
    monkeypatch.setattr(git_ops.time, "monotonic", lambda: clock["now"])

    def slow_listing(side: str, deadline: float) -> list[str]:
        clock["now"] = 11
        return ["app.py"]

    monkeypatch.setattr(repo, "_paths", slow_listing)
    with pytest.raises(TimeoutError):
        repo.code_search("greet")


async def test_registry_schemas_and_basic_calls(history: tuple[Path, str, str]) -> None:
    registry, collector = _builtins(history)
    schemas = registry.schemas()
    assert {schema["function"]["name"] for schema in schemas} == CORE_TOOL_NAMES
    assert "'new'" in await registry.execute("file_read", {"path": "app.py"})
    assert json.loads(await registry.execute("file_find", {"pattern": "*space.py"})) == [
        "renamed space.py"
    ]
    assert "greet" in await registry.execute("code_search", {"query": "greet"})
    assert "diff --git" in await registry.execute("file_read_diff", {"path": "app.py"})
    assert json.loads(await registry.execute("task_done", {"summary": "reviewed"})) == {
        "done": True
    }
    assert collector.done and collector.summary == "reviewed"
    schemas[0]["function"]["name"] = "changed"
    assert registry.schemas()[0]["function"]["name"] != "changed"


async def test_comment_submission_is_validated_and_memory_only(
    history: tuple[Path, str, str],
) -> None:
    registry, collector = _builtins(history)
    comment = {
        "path": "app.py",
        "existing_code": "return 'new'",
        "content": "example",
        "severity": "high",
        "category": "bug",
        "evidence": "offline fixture",
    }
    assert json.loads(await registry.execute("submit_comment", {"comments": [comment]})) == {
        "accepted": 1
    }
    assert len(collector.comments) == 1
    assert "error" in json.loads(
        await registry.execute("submit_comment", {"comments": [{**comment, "start_line": 2}]})
    )
    assert "error" in json.loads(
        await registry.execute(
            "submit_comment", {"comments": [comment, {**comment, "path": ".env"}]}
        )
    )
    assert len(collector.comments) == 1
    assert "workspace" in (history[0] / "app.py").read_text(encoding="utf-8", errors="replace")


async def test_sensitive_rename_diff_is_blocked(history: tuple[Path, str, str]) -> None:
    root, old, new = history
    registry = ToolRegistry()
    register_builtin_tools(
        registry,
        GitRepo(root, old, new),
        {
            "safe.py": FileDiff(
                path="safe.py", old_path=".env", status="renamed", raw_patch="SECRET_SENTINEL"
            )
        },
        CommentCollector(),
    )
    result = await registry.execute("file_read_diff", {"path": "safe.py"})
    assert "error" in json.loads(result) and "SECRET_SENTINEL" not in result


class _Echo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


def test_reserved_and_duplicate_tool_names() -> None:
    registry = ToolRegistry()
    for name in CORE_TOOL_NAMES:
        assert registry.is_reserved(name)
        with pytest.raises(ValueError):
            registry.register(name, "external", _Echo, lambda args: args.text)
    registry.register("echo", "echo", _Echo, lambda args: args.text)
    with pytest.raises(ValueError):
        registry.register("echo", "duplicate", _Echo, lambda args: args.text)


async def test_async_tools_error_results_and_output_cap() -> None:
    registry = ToolRegistry()

    async def echo(args: _Echo) -> dict[str, str]:
        await asyncio.sleep(0)
        return {"echo": args.text}

    registry.register("echo", "echo", _Echo, echo)
    assert json.loads(await registry.execute("echo", {"text": "hello"})) == {"echo": "hello"}
    assert "error" in json.loads(await registry.execute("echo", {"unknown": 1}))
    assert "error" in json.loads(await registry.execute("shell", {}))
    huge = await registry.execute("echo", {"text": "汉" * 100000})
    assert len(huge.encode("utf-8")) <= 64 * 1024


async def test_timeout_is_a_tool_error(
    history: tuple[Path, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry, _ = _builtins(history)

    def timeout(*args: Any, **kwargs: Any) -> None:
        assert kwargs["timeout"] == 10
        assert kwargs["encoding"] == "utf-8" and kwargs["errors"] == "replace"
        assert not kwargs.get("shell", False)
        raise subprocess.TimeoutExpired("git", 10)

    monkeypatch.setattr(subprocess, "run", timeout)
    result = await registry.execute("file_read", {"path": "app.py"})
    assert "TimeoutExpired" in json.loads(result)["error"]


@pytest.mark.parametrize("workspace", [False, True])
def test_explicit_ere_search_and_literal_compatibility(history: tuple[Path, str, str], workspace: bool) -> None:
    root, old, new = history
    repo = GitRepo(root, old, None if workspace else new)
    assert repo.code_search(r"def greet\(.*\)", mode="literal") == []
    assert repo.code_search(r"def greet\(.*\)", mode="regex")[0]["path"] == "app.py"
    assert repo.code_search("SECRET_SENTINEL", mode="regex") == []
    assert repo.code_search("'old'", side="old", mode="regex")[0]["path"] == "app.py"
    with pytest.raises(ValueError, match="mode=literal"):
        repo.code_search("[", mode="regex")
    assert repo.code_search("no_match_at_all", mode="regex") == []
    with pytest.raises(PermissionError):
        repo.code_search(".", path_prefix=".env", mode="regex")


async def test_regex_errors_are_structured_and_not_empty_matches(history: tuple[Path, str, str]) -> None:
    registry, _ = _builtins(history)
    result = json.loads(await registry.execute("code_search", {"query": "[", "mode": "regex"}))
    assert result["category"] == "invalid_regex" and "mode=literal" in result["error"]



def test_worktree_regex_batches_and_private_records_are_inaccessible(history: tuple[Path,str,str], monkeypatch: pytest.MonkeyPatch) -> None:
    root, old, _ = history
    for index in range(60): _write(root,f"batch/f{index}.py","plain content")
    _write(root,".review-agent/runs/events.jsonl","PRIVATE_SENTINEL")
    from review_agent.config import Settings
    from review_agent.pipeline import _prepare
    _write(root,"private-records/events.jsonl","PRIVATE_SENTINEL")
    repo, *_ = _prepare(root,old,None,Settings(trace_dir=root/"private-records"))
    original = repo._run
    greps = []
    def run(args: Any, **kwargs: Any) -> str:
        if args[0] == "grep" and "--no-index" in args: greps.append(args)
        return original(args,**kwargs)
    monkeypatch.setattr(repo,"_run",run)
    assert repo.code_search("PRIVATE_SENTINEL",mode="regex") == []
    assert len(greps) < 10 and any(len(args)>20 for args in greps)
    with pytest.raises(PermissionError): repo.file_read(".review-agent/runs/events.jsonl")
    with pytest.raises(PermissionError): repo.file_read("private-records/events.jsonl")


@pytest.mark.parametrize("workspace", [False, True])
def test_code_search_case_insensitive_and_file_patterns_security(
    history: tuple[Path, str, str], workspace: bool
) -> None:
    root, old, new = history
    repo = GitRepo(root, old, None if workspace else new)
    # Default is case-insensitive.
    hits = repo.code_search("GREET()")
    assert {m["path"] for m in hits} == {"caller.py", "src/inner.py"}
    # Explicit case_sensitive=True narrows to exact case.
    assert repo.code_search("GREET()", case_sensitive=True) == []
    # Include and exclude file_patterns.
    assert [m["path"] for m in repo.code_search("greet()", file_patterns=["src/"])] == [
        "src/inner.py"
    ]
    assert [
        m["path"] for m in repo.code_search("greet()", file_patterns=[":(exclude)src/"])
    ] == ["caller.py"]
    assert [
        m["path"] for m in repo.code_search("greet()", file_patterns=["*.py", "!*inner*"])
    ] == ["caller.py"]
    # file_patterns can never bypass sensitive-file blocking or escape repo.
    assert repo.code_search("SECRET_SENTINEL", file_patterns=[".env", "*"]) == []
    for bad in ["../outside", "/etc/passwd", ":(top)app.py", "C:/Windows"]:
        with pytest.raises(ValueError):
            repo.code_search("greet", file_patterns=[bad])


async def test_builtin_code_search_returns_compact_grouped_text(
    history: tuple[Path, str, str],
) -> None:
    registry, _ = _builtins(history)
    output = await registry.execute(
        "code_search", {"query": "GREET()", "file_patterns": ["src/"]}
    )
    assert output.startswith("File: src/inner.py\n1|greet()")
    assert not output.lstrip().startswith("[")
    empty = await registry.execute("code_search", {"query": "DOES_NOT_EXIST_ANYWHERE"})
    assert empty == "No matches found."


async def test_builtin_file_read_includes_total_lines_and_file_find_supports_keywords(
    history: tuple[Path, str, str],
) -> None:
    registry, _ = _builtins(history)
    read_out = await registry.execute("file_read", {"path": "app.py", "start_line": 1, "end_line": 2})
    assert "File: app.py (Total lines: 2)" in read_out
    assert "LINE_RANGE: 1-2 | TRUNCATED: false" in read_out
    assert "2:     return 'new'" in read_out
    found = json.loads(await registry.execute("file_find", {"pattern": "INNER"}))
    assert found == ["src/inner.py"]
    found_path = json.loads(await registry.execute("file_find", {"pattern": "src/inner"}))
    assert found_path == ["src/inner.py"]


def test_old_side_uses_merge_base_when_base_branch_diverges(tmp_path: Path) -> None:
    root = tmp_path / "diverged"
    root.mkdir()
    _git(root, "init")
    _write(root, "app.py", "def keep():\n    return 'ancestor'\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "ancestor")
    ancestor = _git(root, "rev-parse", "HEAD")

    # Feature PR branches from ancestor and modifies only 1 line.
    _git(root, "checkout", "-b", "feature")
    _write(root, "app.py", "def keep():\n    return 'pr_change'\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "pr change")
    head = _git(root, "rev-parse", "HEAD")

    # Base branch advances independently with 200 extra lines and an unrelated file.
    _git(root, "checkout", ancestor)
    _git(root, "checkout", "-b", "main_tip")
    _write(
        root,
        "app.py",
        "def keep():\n    return 'ancestor'\n" + "def main_only():\n    pass\n" * 50,
    )
    _write(root, "main_extra.py", "MAIN_ONLY_MARKER = 1\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "main advanced")
    base = _git(root, "rev-parse", "HEAD")

    repo = GitRepo(root, base, head)
    assert repo.base_ref == base
    assert repo.old_ref == ancestor
    assert repo.head_ref == head

    diff = repo.get_diff()
    assert "main_extra.py" not in diff and "main_only" not in diff
    assert "pr_change" in diff

    # Old-side reads, searches, and file listings must match merge-base (ancestor), not main_tip.
    old_text = repo.file_read("app.py", 1, 200, side="old")
    assert "ancestor" in old_text and "main_only" not in old_text
    assert repo.code_search("MAIN_ONLY_MARKER", side="old") == []
    assert "main_extra.py" not in repo.file_find("*.py", side="old")



