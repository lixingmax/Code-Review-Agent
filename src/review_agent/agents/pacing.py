"""Calm round pacing, duplicate read/search interception and consecutive empty-round guard."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_DUPLICATE_READ_MIN_CHARS = 120
MAX_CONSECUTIVE_EMPTY_ROUNDS = 3


def _normalize(path: str) -> str:
    clean = path.replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean.lstrip("/")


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


def _search_key(
    arguments: Mapping[str, Any],
) -> tuple[str, str, str, str, bool, tuple[str, ...]] | None:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return None
    mode = arguments.get("mode", "literal")
    side = arguments.get("side", "new")
    case_sensitive = arguments.get("case_sensitive", False)
    raw_prefix = arguments.get("path_prefix")
    raw_patterns = arguments.get("file_patterns")
    if (
        not isinstance(mode, str)
        or not isinstance(side, str)
        or not isinstance(case_sensitive, bool)
    ):
        return None
    if raw_prefix is None:
        prefix = ""
    elif isinstance(raw_prefix, str):
        prefix = _normalize(raw_prefix.strip()) if raw_prefix.strip() else ""
    else:
        return None
    if raw_patterns is None:
        patterns: tuple[str, ...] = ()
    elif isinstance(raw_patterns, Sequence) and not isinstance(raw_patterns, (str, bytes)):
        if any(not isinstance(item, str) for item in raw_patterns):
            return None
        patterns = tuple(sorted(item.replace("\\", "/").strip() for item in raw_patterns))
    else:
        return None
    norm_query = query.casefold() if mode == "literal" and not case_sensitive else query
    return norm_query, prefix, side, mode, case_sensitive, patterns


@dataclass
class LoopPacer:
    """Deterministic per-pass tracker; zero model calls and cache-prefix safe."""

    max_empty_rounds: int = MAX_CONSECUTIVE_EMPTY_ROUNDS
    _reads: dict[tuple[str, str], list[tuple[int, int, int]]] = field(default_factory=dict)
    _searches: dict[tuple[str, str, str, str, bool, tuple[str, ...]], int] = field(
        default_factory=dict
    )
    consecutive_empty_rounds: int = 0

    def reset_cache(self) -> None:
        """Clear cached read/search records after compression replaces old tool outputs."""
        self._reads.clear()
        self._searches.clear()

    def intercept_duplicate_call(
        self, tool_name: str, arguments: Mapping[str, Any], current_round: int
    ) -> str | None:
        """Short-circuit substantial duplicate file_read spans or identical code_search calls."""
        if tool_name == "file_read":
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
        if tool_name == "code_search":
            search_key = _search_key(arguments)
            if search_key is None:
                return None
            prev_round = self._searches.get(search_key)
            if prev_round is not None and prev_round < current_round:
                query = str(arguments.get("query", ""))[:80]
                return json.dumps(
                    {
                        "notice": (
                            f"Already ran identical code_search for {query!r} in round "
                            f"{prev_round}. Refer to the earlier output instead of repeating the "
                            "same search; refine the query/path or conclude with current evidence."
                        ),
                        "duplicate_search": True,
                    },
                    ensure_ascii=False,
                )
        return None

    def record_call(
        self, tool_name: str, arguments: Mapping[str, Any], result: str, current_round: int
    ) -> None:
        if tool_name == "file_read":
            if len(result) < _DUPLICATE_READ_MIN_CHARS:
                return
            key = _read_key(arguments)
            if key is None:
                return
            path, side, start, end = key
            self._reads.setdefault((path, side), []).append((start, end, current_round))
        elif tool_name == "code_search":
            search_key = _search_key(arguments)
            if search_key is not None:
                self._searches.setdefault(search_key, current_round)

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

    def progress_note(
        self,
        *,
        rounds: int,
        max_rounds: int,
        total_tokens: int,
        budget: int,
    ) -> str:
        """Stay silent during normal exploration; emit calm brake cues only near limits."""
        remaining = max(0, max_rounds - rounds)
        pct = min(100, int(total_tokens * 100 / budget)) if budget > 0 else None
        near_round_limit = remaining <= 3 or (max_rounds >= 8 and rounds * 4 >= max_rounds * 3)
        near_budget = pct is not None and pct >= 75
        empty_nudge = self.consecutive_empty_rounds == self.max_empty_rounds - 1
        if not (near_round_limit or near_budget or empty_nudge):
            return ""
        parts = [f"round {rounds}/{max_rounds}"]
        if near_round_limit:
            parts.append(f"{remaining} exploration round(s) left")
        if pct is not None:
            parts.append(f"budget used {pct}%")
        line = "; ".join(parts)
        extras: list[str] = []
        if (
            remaining <= 2
            or (max_rounds >= 8 and rounds * 4 >= max_rounds * 3)
            or (pct is not None and pct >= 80)
        ):
            extras.append("Prioritize remaining key checks and prepare to wrap up.")
        if empty_nudge:
            extras.append(
                "No new evidence in the last 2 rounds; try a different query/mode "
                "(mode=regex or mode=literal) or wrap up with current evidence."
            )
        tail = (" " + " ".join(extras)) if extras else ""
        return f"\n[Review progress: {line}.{tail}]"
