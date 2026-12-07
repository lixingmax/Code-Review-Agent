"""Pinned Git objects or guarded workspace reads; never checkout or execute PR code."""

import fnmatch
import os
import re
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import TypeAdapter

from review_agent.diff.filter import _sensitive
from review_agent.models import RepoPath
from review_agent.tools.registry import bounded_text

Side = Literal["old", "new"]
SearchMode = Literal["literal", "regex"]


class SearchError(ValueError):
    category = "invalid_regex"

_PATH = TypeAdapter(RepoPath)
_PRUNE = {".git", ".venv", "node_modules", "__pycache__", ".review-agent"}
_PIN_ARGS = ["show", "--no-patch", "--no-show-signature", "--format=%H"]
_GREP_ARGS = [
    "grep",
    "--no-color",
    "--no-column",
    "--no-heading",
    "--no-break",
    "-I",
    "-n",
    "-F",
    "-z",
    "-m",
    "50",
]


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("repository operation timed out")
    return min(10, remaining)


def _batches(paths: list[str]) -> list[list[str]]:
    batches: list[list[str]] = [[]]
    size = 0
    for path in paths:
        cost = len(path) * 2 + 20  # Conservative space for Windows quoting/UTF-16.
        if batches[-1] and size + cost > 8000:
            batches.append([])
            size = 0
        batches[-1].append(path)
        size += cost
    return [batch for batch in batches if batch]


def _parse_patterns(patterns: Sequence[str] | None) -> tuple[list[str], list[str]]:
    if not patterns:
        return [], []
    if len(patterns) > 20:
        raise ValueError("at most 20 file_patterns are supported")
    includes: list[str] = []
    excludes: list[str] = []
    for raw in patterns:
        if not isinstance(raw, str) or not raw.strip() or len(raw) > 256:
            raise ValueError("file_patterns entries must be non-empty strings")
        if any(ord(c) < 32 for c in raw):
            raise ValueError("invalid control character in file_patterns")
        exclude = False
        pattern = raw.strip()
        if pattern.startswith(":(exclude)"):
            exclude, pattern = True, pattern.removeprefix(":(exclude)")
        elif pattern.startswith("!"):
            exclude, pattern = True, pattern[1:]
        pattern = pattern.replace("\\", "/")
        while pattern.startswith("./"):
            pattern = pattern[2:]
        if not pattern or ":" in pattern or pattern.startswith("/") or ".." in pattern.split("/"):
            raise ValueError("file_patterns must stay within the repository")
        (excludes if exclude else includes).append(pattern)
    return includes, excludes


def _match_pattern(path: str, pattern: str) -> bool:
    if pattern.endswith("/"):
        prefix = pattern.rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    if "/" not in pattern:
        return fnmatch.fnmatchcase(PurePosixPath(path).name, pattern) or fnmatch.fnmatchcase(
            path, pattern
        )
    if fnmatch.fnmatchcase(path, pattern):
        return True
    if "**/" in pattern:
        return fnmatch.fnmatchcase(path, pattern.replace("**/", ""))
    return False


def _matches_patterns(path: str, includes: list[str], excludes: list[str]) -> bool:
    if includes and not any(_match_pattern(path, pat) for pat in includes):
        return False
    return not any(_match_pattern(path, pat) for pat in excludes)


class GitRepo:
    def __init__(
        self,
        repo_path: str | Path,
        base_ref: str = "HEAD",
        head_ref: str | None = None,
    ) -> None:
        self.root = Path(repo_path).resolve(strict=True)
        if not (self.root / ".git").exists():
            raise ValueError("repo_path must be a Git checkout root")
        self.base_ref = self._pin(base_ref)
        self.head_ref = self._pin(head_ref) if head_ref is not None else None
        self.old_ref = self._resolve_old_ref()

    def _run(self, args: list[str], *, no_match_ok: bool = False, timeout: float = 10) -> str:
        if args[0] not in {"show", "grep", "ls-tree", "diff", "merge-base"}:
            raise ValueError("only read-only Git object commands are supported")
        env = {
            key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")
        }
        env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_OPTIONAL_LOCKS="0")
        command = ["git", "--no-pager", "-c", "core.quotePath=false", "-c", "core.fsmonitor=false"]
        result = subprocess.run(
            [*command, "-C", str(self.root), *args],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=min(10, timeout),
            env=env,
        )
        if result.returncode and not (no_match_ok and result.returncode == 1):
            raise RuntimeError(f"git {args[0]} failed: {result.stderr.strip()}")
        return result.stdout

    def _pin(self, ref: str) -> str:
        if ref.startswith("-") or re.fullmatch(r"[A-Za-z0-9_./~^{}@-]{1,200}", ref) is None:
            raise ValueError("invalid commit reference")
        commit = self._run([*_PIN_ARGS, f"{ref}^{{commit}}", "--"]).strip()
        if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit) is None:
            raise ValueError("reference must resolve to exactly one commit")
        return commit

    def check_path(self, path: str) -> str:
        normalized = _PATH.validate_python(path)
        if ":" in normalized or len(normalized) > 4096 or any(ord(c) < 32 for c in normalized):
            raise ValueError("unsupported repository path")
        normalized = PurePosixPath(normalized).as_posix()
        if any(p.rstrip(" .").casefold() == ".git" for p in normalized.split("/")):
            raise PermissionError("Git metadata is not accessible")
        if ".review-agent" in {part.casefold() for part in normalized.split("/")}:
            raise PermissionError("private process records are not accessible")
        if _sensitive(normalized):
            raise PermissionError("sensitive paths are not accessible")
        return normalized

    def _workspace_path(self, path: str) -> Path:
        normalized = self.check_path(path)
        resolved = (self.root / normalized).resolve()
        if not resolved.is_relative_to(self.root):
            raise PermissionError("path escapes repository root")
        self.check_path(resolved.relative_to(self.root).as_posix())
        return resolved

    def _resolve_old_ref(self) -> str:
        """Align the old side with the merge-base commit used by three-dot PR diffs."""
        if self.head_ref is None:
            return self.base_ref
        output = self._run(["merge-base", self.base_ref, self.head_ref], no_match_ok=True).strip()
        ancestor = output.splitlines()[0].strip() if output else ""
        if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", ancestor):
            return ancestor
        return self.base_ref

    def _ref(self, side: Side) -> str:
        if side not in {"old", "new"}:
            raise ValueError("side must be old or new")
        return self.head_ref if side == "new" and self.head_ref is not None else self.old_ref

    def get_diff(self) -> str:
        comparison = f"{self.old_ref}..{self.head_ref}" if self.head_ref else self.base_ref
        args = ["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--find-renames"]
        return self._run(
            args + ["--src-prefix=a/", "--dst-prefix=b/", "--unified=3", comparison, "--"]
        )

    def _object_paths(self, side: Side, deadline: float) -> list[str]:
        paths = []
        output = self._run(["ls-tree", "-r", "-z", self._ref(side)], timeout=_remaining(deadline))
        for entry in output.split("\0"):
            _remaining(deadline)
            if not entry:
                continue
            metadata, path = entry.split("\t", 1)
            if metadata.split()[0] not in {"100644", "100755"}:
                continue
            try:
                paths.append(self.check_path(path))
            except (ValueError, PermissionError):
                continue
        return paths

    def _paths(self, side: Side, deadline: float) -> list[str]:
        self._ref(side)
        if self.head_ref is not None or side == "old":
            return self._object_paths(side, deadline)
        paths: list[str] = []
        for directory, dirs, files in os.walk(self.root, followlinks=False):
            _remaining(deadline)
            safe_dirs = []
            for name in dirs:
                if name.casefold() in _PRUNE:
                    continue
                try:
                    self._workspace_path((Path(directory) / name).relative_to(self.root).as_posix())
                    safe_dirs.append(name)
                except (ValueError, PermissionError, OSError):
                    continue
            dirs[:] = sorted(safe_dirs)
            for name in sorted(files):
                _remaining(deadline)
                relative = (Path(directory) / name).relative_to(self.root).as_posix()
                try:
                    self._workspace_path(relative)
                    paths.append(self.check_path(relative))
                except (ValueError, PermissionError, OSError):
                    continue
        return paths

    def _read(self, path: str, side: Side) -> str:
        path = self.check_path(path)
        ref = self._ref(side)
        if self.head_ref is None and side == "new":
            target = self._workspace_path(path)
            if not target.is_file():
                raise ValueError("path is not a regular workspace file")
            with target.open(encoding="utf-8", errors="replace") as stream:
                content = stream.read()
        else:
            entry = self._run(["ls-tree", "-z", ref, "--", f":(literal){path}"])
            if not entry or entry.split(" ", 1)[0] not in {"100644", "100755"}:
                raise FileNotFoundError("path is not a regular file in this commit")
            content = self._run(["show", "--no-ext-diff", "--no-textconv", f"{ref}:{path}"])
        if "\0" in content:
            raise ValueError("binary file content is not accessible as source")
        return content

    def file_read(
        self, path: str, start_line: int = 1, end_line: int = 300, side: Side = "new"
    ) -> str:
        if start_line < 1 or end_line < start_line:
            raise ValueError("invalid line range")
        lines = self._read(path, side).split("\n")
        if lines[-1] == "":
            lines.pop()
        end_line = min(end_line, start_line + 299)
        return bounded_text(
            "\n".join(
                f"{number}: {lines[number - 1].rstrip(chr(13))[:2000]}"
                for number in range(start_line, min(end_line, len(lines)) + 1)
            )
        )

    def file_read_with_meta(
        self, path: str, start_line: int = 1, end_line: int = 200, side: Side = "new"
    ) -> str:
        """Read lines with compact total-line and truncation metadata for tool output."""
        if start_line < 1 or end_line < start_line:
            raise ValueError("invalid line range")
        clean = self.check_path(path)
        lines = self._read(clean, side).split("\n")
        if lines[-1] == "":
            lines.pop()
        total = len(lines)
        capped_end = min(end_line, start_line + 299)
        actual_end = min(capped_end, total)
        truncated = capped_end < min(end_line, total)
        body = "\n".join(
            f"{number}: {lines[number - 1].rstrip(chr(13))[:2000]}"
            for number in range(start_line, actual_end + 1)
        )
        range_label = f"{start_line}-{actual_end}" if actual_end >= start_line else "empty"
        header = (
            f"File: {clean} (Total lines: {total})\n"
            f"LINE_RANGE: {range_label} | TRUNCATED: {str(truncated).lower()}"
        )
        return bounded_text(f"{header}\n{body}" if body else header)

    def file_find(self, pattern: str, side: Side = "new") -> list[str]:
        if not pattern or ":" in pattern or any(ord(c) < 32 for c in pattern):
            raise ValueError("invalid file pattern")
        pattern = pattern.replace("\\", "/")
        if pattern.startswith("/") or ".." in pattern.split("/"):
            raise ValueError("file pattern must stay in the repository")
        has_glob = any(ch in pattern for ch in "*?[")
        lowered = pattern.casefold()
        matches: list[str] = []
        for path in self._paths(side, time.monotonic() + 10):
            if has_glob:
                hit = fnmatch.fnmatchcase(path.casefold(), lowered) or (
                    lowered.startswith("**/") and fnmatch.fnmatchcase(path.casefold(), lowered[3:])
                )
            else:
                target = path.casefold() if "/" in lowered else PurePosixPath(path).name.casefold()
                hit = lowered in target
            if hit:
                matches.append(path)
                if len(matches) == 100:
                    break
        return matches

    def code_search(
        self,
        query: str,
        path_prefix: str | None = None,
        side: Side = "new",
        mode: SearchMode = "literal",
        *,
        case_sensitive: bool = False,
        file_patterns: Sequence[str] | None = None,
    ) -> list[dict[str, str | int]]:
        if not query or len(query) > 2000 or "\0" in query or "\n" in query or "\r" in query:
            raise ValueError("query must be non-empty single-line text")
        if mode not in {"literal", "regex"}:
            raise ValueError("mode must be literal or regex")
        prefix = self.check_path(path_prefix) if path_prefix is not None else None
        includes, excludes = _parse_patterns(file_patterns)
        deadline = time.monotonic() + 10
        if mode == "regex":
            validate_args = ["grep", "-E"]
            if not case_sensitive:
                validate_args.append("-i")
            validate_args += [
                "-e",
                query,
                self._ref(side),
                "--",
                ":(literal)__review_agent_validate_regex__",
            ]
            try:
                self._run(validate_args, no_match_ok=True, timeout=_remaining(deadline))
            except RuntimeError as exc:
                if not any(
                    word in str(exc).lower()
                    for word in ("invalid", "unmatched", "regular expression", "repetition")
                ):
                    raise
                raise SearchError(
                    "Invalid Git ERE expression or unsupported regex; "
                    "check unmatched brackets/grouping or repetition, or use mode=literal."
                ) from None
        paths = [
            p
            for p in self._paths(side, deadline)
            if (prefix is None or p == prefix or p.startswith(prefix + "/"))
            and _matches_patterns(p, includes, excludes)
        ]
        matches: list[dict[str, str | int]] = []
        local = self.head_ref is None and side == "new"
        needle = query if case_sensitive else query.casefold()
        for batch in [[path] for path in paths] if local and mode == "literal" else _batches(paths):
            _remaining(deadline)
            if local and mode == "literal":
                path = batch[0]
                try:
                    content = self._read(path, side)
                except (OSError, ValueError, PermissionError):
                    continue
                rows = [
                    (path, n, text)
                    for n, text in enumerate(content.split("\n"), 1)
                    if needle in (text if case_sensitive else text.casefold())
                ]
            else:
                args = ["-E" if arg == "-F" and mode == "regex" else arg for arg in _GREP_ARGS]
                if not case_sensitive:
                    args.append("-i")
                if local:
                    # Resolve and validate each candidate before --no-index reads it.
                    for path in batch:
                        self._workspace_path(path)
                    args += ["--no-index", "-e", query, "--", *batch]
                else:
                    args += ["-e", query, self._ref(side), "--", *[f":(literal){p}" for p in batch]]
                try:
                    output = self._run(args, no_match_ok=True, timeout=_remaining(deadline))
                except RuntimeError as exc:
                    if mode == "regex" and any(
                        word in str(exc).lower()
                        for word in ("invalid", "unmatched", "regular expression")
                    ):
                        raise SearchError(
                            "Invalid Git ERE expression; correct grouping/escaping "
                            "or use mode=literal."
                        ) from None
                    raise
                rows = []
                for line in output.split("\n"):
                    if line:
                        name, number, text = line.split("\0", 2)
                        path = name if local else name.removeprefix(self._ref(side) + ":")
                        if path in batch:
                            rows.append((path, int(number), text))
            _remaining(deadline)
            for path, number, text in rows:
                matches.append({"path": path, "line": number, "text": text.rstrip("\r")[:2000]})
                if len(matches) == 50:
                    return matches
        return matches
