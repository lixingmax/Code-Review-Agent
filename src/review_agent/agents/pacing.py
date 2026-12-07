"""Calm round pacing, duplicate-read interception and consecutive empty-round guard."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_DUPLICATE_READ_MIN_CHARS = 120
MAX_CONSECUTIVE_EMPTY_ROUNDS = 3


def _normalize(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _read_key(arguments: Mapping[str, Any]) -> tuple[str, str, int, int] | None:
    raw_path = arguments.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    side = arguments.get("side", "new")
    start = arguments.get("start_line", 1)
    end = arguments.get("end_line", 200)
    if (
        not isinstance(side, str)
        or type(start) is not int
        or type(end) is not int
        or start < 1
        or end < start
    ):
        return None
    return _normalize(raw_path), side, start, end


@dataclass
class LoopPacer:
    """Deterministic per-pass tracker; zero model calls and cache-prefix safe."""

    review_paths: tuple[str, ...] = ()
    max_empty_rounds: int = MAX_CONSECUTIVE_EMPTY_ROUNDS
    _inspected: set[str] = field(default_factory=set)
    _reads: dict[tuple[str, str], list[tuple[int, int, int]]] = field(default_factory=dict)
    consecutive_empty_rounds: int = 0

    def __post_init__(self) -> None:
        self.review_paths = tuple(_normalize(path) for path in self.review_paths if path)

    def reset_reads(self) -> None:
        """Clear cached read spans after compression replaces old source text."""
        self._reads.clear()

    def intercept_duplicate_read(
        self, tool_name: str, arguments: Mapping[str, Any], current_round: int
    ) -> str | None:
        """Short-circuit substantial file_read spans already present in history."""
        if tool_name != "file_read":
            return None
        key = _read_key(arguments)
        if key is None:
            return None
        path, side, start, end = key
        for prev_start, prev_end, prev_round in self._reads.get((path, side), ()):
            if prev_round < current_round and prev_start <= start and end <= prev_end:
                return json.dumps(
                    {
                        "notice": (
                            f"Already read {path}:{prev_start}-{prev_end} ({side}) in round "
                            f"{prev_round}. Refer to the earlier output instead of re-reading; "
                            "inspect another range/file or conclude with current evidence."
                        ),
                        "duplicate_read": True,
                    },
                    ensure_ascii=False,
                )
        return None

    def record_read(
        self, tool_name: str, arguments: Mapping[str, Any], result: str, current_round: int
    ) -> None:
        if tool_name != "file_read" or len(result) < _DUPLICATE_READ_MIN_CHARS:
            return
        key = _read_key(arguments)
        if key is None:
            return
        path, side, start, end = key
        self._reads.setdefault((path, side), []).append((start, end, current_round))

    def mark_inspected(self, tool_name: str, arguments: Mapping[str, Any]) -> None:
        if not self.review_paths:
            return
        if tool_name in {"file_read", "file_read_diff"}:
            path = arguments.get("path")
            if isinstance(path, str):
                self._inspected.add(_normalize(path))
        elif tool_name == "code_search":
            prefix = arguments.get("path_prefix")
            if isinstance(prefix, str) and prefix.strip():
                clean = _normalize(prefix)
                if clean in self.review_paths:
                    self._inspected.add(clean)
        elif tool_name == "submit_comment":
            comments = arguments.get("comments")
            if isinstance(comments, Sequence) and not isinstance(comments, (str, bytes)):
                for item in comments:
                    if isinstance(item, Mapping) and isinstance(item.get("path"), str):
                        self._inspected.add(_normalize(item["path"]))

    @staticmethod
    def is_useful_result(
        tool_name: str, result: str, *, failed: bool, deduplicated: bool
    ) -> bool:
        if failed or deduplicated:
            return False
        if tool_name in {"submit_comment", "task_done"}:
            return True
        stripped = result.strip()
        if not stripped:
            return False
        if tool_name in {"code_search", "file_find"}:
            if stripped.casefold() == "no matches found.":
                return False
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return True
            if isinstance(parsed, list) and len(parsed) == 0:
                return False
        return True

    def note_round(self, *, has_progress: bool) -> bool:
        """Update empty-round streak; return True when consecutive limit is reached."""
        if has_progress:
            self.consecutive_empty_rounds = 0
            return False
        self.consecutive_empty_rounds += 1
        return self.consecutive_empty_rounds >= self.max_empty_rounds

    def uninspected_files(self) -> list[str]:
        return [path for path in self.review_paths if path not in self._inspected]

    def progress_note(
        self,
        *,
        rounds: int,
        max_rounds: int,
        total_tokens: int,
        budget: int,
    ) -> str:
        """Emit a calm status line only when an actionable signal is active."""
        remaining = max(0, max_rounds - rounds)
        pct = min(100, int(total_tokens * 100 / budget)) if budget > 0 else None
        uninspected = self.uninspected_files()
        low_budget_or_rounds = remaining <= 3 or (pct is not None and pct >= 75)
        empty_nudge = self.consecutive_empty_rounds == self.max_empty_rounds - 1
        if not (uninspected or low_budget_or_rounds or empty_nudge):
            return ""
        parts = [f"round {rounds}/{max_rounds}"]
        if remaining <= 3:
            parts.append(f"{remaining} exploration round(s) left")
        if pct is not None:
            parts.append(f"budget used {pct}%")
        line = "; ".join(parts)
        extras: list[str] = []
        if remaining <= 2 or (pct is not None and pct >= 80):
            extras.append("Prioritize remaining key checks and prepare to wrap up.")
        if uninspected:
            preview = ", ".join(uninspected[:5])
            suffix = f" (+{len(uninspected) - 5} more)" if len(uninspected) - 5 > 0 else ""
            extras.append(f"Uninspected review files: {preview}{suffix}.")
        if empty_nudge:
            extras.append(
                "No new evidence in the last 2 rounds; try a different query/mode "
                "(mode=regex or mode=literal) or wrap up with current evidence."
            )
        tail = (" " + " ".join(extras)) if extras else ""
        return f"\n[Review progress: {line}.{tail}]"
