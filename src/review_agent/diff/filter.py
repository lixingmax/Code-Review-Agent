"""File selection with mandatory binary/secret blocking before user preferences."""

import fnmatch
import re
from pathlib import PurePosixPath

from review_agent.config import FilterConfig
from review_agent.models import DiffHunk, DiffLine, FileDiff, SkippedFile

_BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".woff",
    ".woff2",
    ".ttf",
    ".mp3",
    ".mp4",
    ".zip",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".rar",
    ".tar",
    ".exe",
    ".dll",
    ".so",
    ".bin",
    ".pyc",
}
_SECRET_NAMES = {
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    ".netrc",
    "_netrc",
    ".pgpass",
    ".npmrc",
    ".pypirc",
}
_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")
_TEMPLATE_SUFFIXES = (".example", ".sample", ".template")
_LOCK_NAMES = {
    "package-lock.json",
    "npm-shrinkwrap.json",
    "uv.lock",
    "yarn.lock",
    "cargo.lock",
    "go.sum",
    "poetry.lock",
    "pipfile.lock",
    "pnpm-lock.yaml",
    "composer.lock",
    "gemfile.lock",
}
_GENERATED_DIRS = {"node_modules", "__pycache__", ".venv", "dist", "build", ".pytest_cache"}
_GENERATED_PATTERNS = ("*.min.js", "*.min.css", "*.map", "*.generated.*", "*_pb2.py")
_DOC_DIRS = {"docs", "doc"}
_DOC_SUFFIXES = {".md", ".markdown", ".mdx", ".rst"}
_TEST_DIRS = {"tests", "test", "__tests__", "__snapshots__", "testdata"}
_TEST_PATTERNS = (
    "test_*.py",
    "*_test.py",
    "*_test.go",
    "*_test.rs",
    "*_tests.rs",
    "*.test.js",
    "*.test.jsx",
    "*.test.ts",
    "*.test.tsx",
    "*.test.mjs",
    "*.test.cjs",
    "*.spec.js",
    "*.spec.jsx",
    "*.spec.ts",
    "*.spec.tsx",
    "*.spec.mjs",
    "*.spec.cjs",
    "*test.java",
    "*tests.java",
    "*test.kt",
    "*tests.kt",
    "*test.swift",
    "*tests.swift",
    "*_spec.rb",
    "*.snap",
)
_PREFIX = {"context": " ", "added": "+", "removed": "-"}


def _sensitive(path: str) -> bool:
    parts = [part.rstrip(" .").casefold() for part in path.replace("\\", "/").split("/")]
    for index, part in enumerate(parts):
        if part.startswith(".env") and (
            index < len(parts) - 1 or not part.endswith(_TEMPLATE_SUFFIXES)
        ):
            return True
        if part in _SECRET_NAMES or part.endswith(_SECRET_SUFFIXES):
            return True
    return len(parts) >= 2 and parts[-2:] == [".aws", "credentials"]


def _matches(path: str, patterns: list[str]) -> bool:
    """Case-sensitive, repository-relative globs; **/ also matches at the root."""
    for pattern in patterns:
        pattern = pattern.replace("\\", "/").removeprefix("/")
        if fnmatch.fnmatchcase(path, pattern):
            return True
        if pattern.startswith("**/") and fnmatch.fnmatchcase(path, pattern[3:]):
            return True
    return False


def _default_reason(path: str) -> str | None:
    pure = PurePosixPath(path.casefold())
    if pure.name in _LOCK_NAMES or pure.name.endswith(".lock"):
        return "lockfile"
    if any(part in _GENERATED_DIRS for part in pure.parts) or any(
        fnmatch.fnmatchcase(pure.name, pattern) for pattern in _GENERATED_PATTERNS
    ):
        return "generated_file"
    return None


def _optional_default_reason(path: str, config: FilterConfig) -> str | None:
    pure = PurePosixPath(path.casefold())
    if config.skip_docs and (
        pure.suffix in _DOC_SUFFIXES
        or pure.name == "readme"
        or any(part in _DOC_DIRS for part in pure.parts[:-1])
    ):
        return "doc_file"
    if config.skip_tests and (
        any(part in _TEST_DIRS for part in pure.parts[:-1])
        or any(fnmatch.fnmatchcase(pure.name, pattern) for pattern in _TEST_PATTERNS)
    ):
        return "test_file"
    return None


def _truncate(diff: FileDiff, limit: int) -> FileDiff | None:
    """Keep complete lines with honest hunk counts; never keep the full new_content."""
    first_hunk = re.search(r"(?m)^@@ ", diff.raw_patch)
    if first_hunk is None:
        return None
    patch = diff.raw_patch[: first_hunk.start()]
    hunks: list[DiffHunk] = []
    stop = False
    for hunk in diff.hunks:
        kept: list[DiffLine] = []
        body: list[str] = []
        body_size = old_count = new_count = 0
        header = ""
        old_start, new_start = hunk.old_start, hunk.new_start
        for line in hunk.lines:
            old_next = old_count + (line.type != "added")
            new_next = new_count + (line.type != "removed")
            # Empty ranges anchor after the preceding line, unlike non-empty ranges.
            old_next_start = hunk.old_start - int(old_next == 0 and hunk.old_count > 0)
            new_next_start = hunk.new_start - int(new_next == 0 and hunk.new_count > 0)
            next_header = f"@@ -{old_next_start},{old_next} +{new_next_start},{new_next} @@\n"
            text = _PREFIX[line.type] + line.content + "\n"
            if len(patch) + len(next_header) + body_size + len(text) > limit:
                stop = True
                break
            kept.append(line)
            body.append(text)
            body_size += len(text)
            old_count, new_count, header = old_next, new_next, next_header
            old_start, new_start = old_next_start, new_next_start
        if kept:
            hunks.append(
                hunk.model_copy(
                    update={
                        "lines": kept,
                        "old_start": old_start,
                        "new_start": new_start,
                        "old_count": old_count,
                        "new_count": new_count,
                    }
                )
            )
            patch += header + "".join(body)
        if stop:
            break
    if not any(line.type != "context" for hunk in hunks for line in hunk.lines):
        return None
    return diff.model_copy(
        update={
            "raw_patch": patch,
            "hunks": hunks,
            "new_content": None,
            "insertions": sum(line.type == "added" for hunk in hunks for line in hunk.lines),
            "deletions": sum(line.type == "removed" for hunk in hunks for line in hunk.lines),
        }
    )


def filter_diffs(
    file_diffs: list[FileDiff],
    config: FilterConfig | None = None,
) -> tuple[list[FileDiff], list[SkippedFile]]:
    """Select files without mutating input; include narrows selection, exclude wins.

    Includes never bypass mandatory or default filters. Both rename paths are checked.
    A truncated file appears in kept and in skipped_files with reason diff_truncated;
    if no changed line fits the budget, the whole file is skipped as diff_too_large.
    """
    config = config if config is not None else FilterConfig()
    kept: list[FileDiff] = []
    skipped: list[SkippedFile] = []
    for diff in file_diffs:
        paths = [diff.path] + ([diff.old_path] if diff.old_path is not None else [])
        reason: str | None = None
        if diff.is_binary or any(
            PurePosixPath(p.casefold()).suffix in _BINARY_SUFFIXES for p in paths
        ):
            reason = "binary_file"
        elif any(_sensitive(p) for p in paths):
            reason = "sensitive_path"
        elif any(_matches(p, config.exclude) for p in paths):
            reason = "user_excluded"
        elif config.include and not any(_matches(p, config.include) for p in paths):
            reason = "not_included"
        else:
            reason = next((r for p in paths if (r := _default_reason(p)) is not None), None)
            if reason is None:
                reason = _optional_default_reason(diff.path, config)
        if reason is not None:
            skipped.append(SkippedFile(path=diff.path, reason=reason))
        elif len(diff.raw_patch) > config.max_diff_chars:
            truncated = _truncate(diff, config.max_diff_chars)
            if truncated is not None:
                kept.append(truncated)
            skipped.append(
                SkippedFile(
                    path=diff.path,
                    reason="diff_truncated" if truncated is not None else "diff_too_large",
                )
            )
        else:
            kept.append(diff)
    return kept, skipped
