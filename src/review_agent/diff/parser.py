"""Parse ordinary Git unified patches without executing Git or reading files."""

import re

from pydantic import TypeAdapter

from review_agent.models import DiffHunk, DiffLine, FileDiff, RepoPath

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:.*)$")
_QUOTED = re.compile(r'"(?:\\.|[^"\\])*"')
_PATH = TypeAdapter(RepoPath)
_ESCAPES = dict(zip('abtnvfr\\"', b'\a\b\t\n\v\f\r\\"', strict=True))


def _decode_path(value: str) -> str:
    """Decode Git's C-quoted UTF-8 bytes, including octal escapes."""
    if not value.startswith('"'):
        return value
    if _QUOTED.fullmatch(value) is None:
        raise ValueError("invalid quoted Git path")
    result = bytearray()
    index = 1
    while index < len(value) - 1:
        char = value[index]
        index += 1
        if char != "\\":
            result.extend(char.encode("utf-8", errors="replace"))
        elif value[index] in "01234567":
            match = re.match(r"[0-7]{1,3}", value[index:])
            assert match is not None
            result.append(int(match[0], 8))
            index += len(match[0])
        else:
            escaped = value[index]
            if escaped not in _ESCAPES:
                raise ValueError("unsupported Git path escape")
            result.append(_ESCAPES[escaped])
            index += 1
    return result.decode("utf-8", errors="replace")


def _path(value: str, *, prefixed: bool = True) -> str | None:
    decoded = _decode_path(value)
    if decoded == "/dev/null":
        return None
    if prefixed and decoded.startswith(("a/", "b/")):
        decoded = decoded[2:]
    return _PATH.validate_python(decoded)


def _header_paths(header: str) -> tuple[str, str]:
    if header.startswith('"'):
        first = _QUOTED.match(header)
        if first is None:
            raise ValueError("invalid Git file header")
        pairs = [(first[0], header[first.end() :].lstrip())]
    else:
        pairs = [
            (header[: m.start()], header[m.end() :]) for m in re.finditer(r' (?=b/|"b/)', header)
        ]
    decoded: list[tuple[str | None, str | None]] = []
    for old, new in pairs:
        try:
            decoded.append((_path(old), _path(new)))
        except ValueError:
            # A delimiter inside a filename can create an invalid speculative path.
            continue
    # Equal paths disambiguate ordinary filenames containing spaces and ' b/'.
    pair = next((pair for pair in decoded if pair[0] == pair[1]), decoded[0] if decoded else None)
    if pair is None or pair[0] is None or pair[1] is None:
        raise ValueError("missing paths in Git file header")
    return pair


class _FileParser:
    def __init__(self, header: str) -> None:
        old, new = _header_paths(header.removeprefix("diff --git "))
        self.file = FileDiff(path=new, old_path=old, status="renamed" if old != new else "modified")
        self.patch: list[str] = [header]
        self.hunk: DiffHunk | None = None
        self.in_hunk = False
        self.old_line = self.new_line = 0
        self.old_left = self.new_left = 0

    def consume(self, line: str) -> None:
        self.patch.append(line)
        if line == "\\ No newline at end of file":
            return
        # Consume code before interpreting metadata: '+++x' can be added code.
        if self.in_hunk:
            self._consume_code(line)
            return
        match = _HUNK.match(line)
        if match:
            old, old_count, new, new_count = match.groups()
            self.hunk = DiffHunk(
                old_start=int(old),
                old_count=int(old_count) if old_count is not None else 1,
                new_start=int(new),
                new_count=int(new_count) if new_count is not None else 1,
            )
            self.file.hunks.append(self.hunk)
            self.old_line, self.new_line = self.hunk.old_start, self.hunk.new_start
            self.old_left, self.new_left = self.hunk.old_count, self.hunk.new_count
            self.in_hunk = bool(self.old_left or self.new_left)
        elif line.startswith("--- "):
            self.file.old_path = _path(line[4:].split("\t", 1)[0])
        elif line.startswith("+++ "):
            path = _path(line[4:].split("\t", 1)[0])
            if path is not None:
                self.file.path = path
        elif line.startswith("new file mode "):
            self.file.status, self.file.old_path = "added", None
        elif line.startswith("deleted file mode "):
            self.file.status = "deleted"
        elif line.startswith("rename from "):
            self.file.status = "renamed"
            self.file.old_path = _path(line[12:], prefixed=False)
        elif line.startswith("rename to "):
            path = _path(line[10:], prefixed=False)
            if path is None:
                raise ValueError("rename destination cannot be /dev/null")
            self.file.status, self.file.path = "renamed", path
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            self.file.is_binary = True
        elif line.startswith(("@@", "+", "-", " ")) and not self.file.is_binary:
            raise ValueError("unexpected patch content outside a hunk")

    def _consume_code(self, line: str) -> None:
        if not line or line[0] not in " +-":
            raise ValueError("invalid or truncated diff hunk")
        marker = line[0]
        old_side, new_side = marker != "+", marker != "-"
        if (old_side and self.old_left <= 0) or (new_side and self.new_left <= 0):
            raise ValueError("hunk line counts do not match its contents")
        assert self.hunk is not None
        self.hunk.lines.append(
            DiffLine(
                type={" ": "context", "+": "added", "-": "removed"}[marker],
                content=line[1:],
                old_line=self.old_line if old_side else None,
                new_line=self.new_line if new_side else None,
            )
        )
        self.old_line += old_side
        self.new_line += new_side
        self.old_left -= old_side
        self.new_left -= new_side
        self.file.insertions += marker == "+"
        self.file.deletions += marker == "-"
        self.in_hunk = bool(self.old_left or self.new_left)

    def finish(self, *, trailing_newline: bool) -> FileDiff:
        if self.in_hunk:
            raise ValueError("diff ends before the declared hunk is complete")
        self.file.raw_patch = "\n".join(self.patch) + ("\n" if trailing_newline else "")
        return self.file


def parse_diff(patch: str) -> list[FileDiff]:
    """Parse git diff text, normalizing CRLF and rejecting malformed/truncated hunks.

    Combined merge diffs are unsupported. No file contents are fetched here.
    """
    normalized = patch.replace("\r\n", "\n")
    lines = normalized.split("\n")
    trailing_newline = normalized.endswith("\n")
    if trailing_newline:
        lines.pop()
    files: list[FileDiff] = []
    current: _FileParser | None = None
    for line in lines:
        if line.startswith("diff --git "):
            if current is not None:
                files.append(current.finish(trailing_newline=True))
            current = _FileParser(line)
        elif current is not None:
            current.consume(line)
        elif line.strip():
            raise ValueError("expected a standard Git unified diff")
    if current is not None:
        files.append(current.finish(trailing_newline=trailing_newline))
    return files
