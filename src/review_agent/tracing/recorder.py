"""Append and flush bounded, redacted JSONL events; recording never stops review."""

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from review_agent.tracing.types import TraceEvent

logger = logging.getLogger(__name__)
_SECRET_KEY = re.compile(r"(?i)(api.?key|authorization|password|github_token|secret)")
_SECRET_TEXT = re.compile(r"(?i)(Bearer\s+)[^\s\"']+|\b(?:sk-|ghp_|github_pat_)[A-Za-z0-9_-]{8,}")


class TraceRecorder:
    def __init__(
        self, directory: Path | None, *, secrets: Sequence[str] = (), max_bytes: int = 262144
    ) -> None:
        self.run_id = uuid4().hex
        self.path = directory.resolve() / self.run_id if directory is not None else None
        self.status = "disabled" if directory is None else "active"
        self.warnings: list[str] = []
        self._secrets = sorted((s for s in secrets if s), key=len, reverse=True)
        self._max_bytes = max(2048, max_bytes)
        self._start = time.monotonic()
        self._seq = 0
        self._lock = threading.RLock()
        self._stream: Any = None
        if self.path is not None:
            try:
                self.path.mkdir(parents=True, exist_ok=False)
                self._stream = (self.path / "events.jsonl").open(
                    "x", encoding="utf-8", errors="replace"
                )
            except OSError:
                self._fail()

    def _fail(self) -> None:
        if self.status != "failed":
            self.status = "failed"
            self.warnings.append("Process recording failed; trace is incomplete.")
            logger.warning(self.warnings[-1])

    def clean(self, value: Any) -> Any:
        # Serialize first: frozen snapshot, never references mutable model response/history.
        if isinstance(value, dict):
            return {
                self.clean(str(k)): "[REDACTED]" if _SECRET_KEY.search(str(k)) else self.clean(v)
                for k, v in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [self.clean(v) for v in value]
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[REDACTED]")
            return (
                _SECRET_TEXT.sub("[REDACTED]", value)
                .encode("utf-8", errors="replace")
                .decode("utf-8")
            )
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return self.clean(str(value))

    def write_file(self, name: str, payload: Any) -> None:
        if self.status != "active" or self.path is None:
            return
        if name not in {"manifest.json", "report.json"}:
            raise ValueError("unsupported trace artifact")
        try:
            (self.path / name).write_text(
                json.dumps(self.clean(payload), ensure_ascii=False, indent=2),
                encoding="utf-8",
                errors="replace",
            )
        except Exception:  # noqa: BLE001 -- malformed trace values cannot abort a review.
            self._fail()

    def update_manifest(self, sample: dict[str, Any]) -> None:
        if self.status != "active" or self.path is None:
            return
        try:
            data = json.loads(
                (self.path / "manifest.json").read_text(encoding="utf-8", errors="replace")
            )
            self.write_file("manifest.json", {**data, "sample": sample})
        except Exception:  # noqa: BLE001 -- process recording cannot interrupt review.
            self._fail()

    def emit(self, kind: str, payload: dict[str, Any], **context: Any) -> str | None:
        try:
            return self._emit(kind, payload, **context)
        except Exception:  # noqa: BLE001 -- observability must never alter the review outcome.
            self._fail()
            return None

    def _emit(self, kind: str, payload: dict[str, Any], **context: Any) -> str | None:
        if self.status != "active":
            return None
        with self._lock:
            self._seq += 1
            event = TraceEvent(
                run_id=self.run_id,
                event_id=uuid4().hex,
                seq=self._seq,
                timestamp_utc=datetime.now(UTC),
                elapsed_ms=(time.monotonic() - self._start) * 1000,
                type=kind,
                payload=self.clean(payload),
                **context,
            )
            data = event.model_dump(mode="json")
            raw = json.dumps(data, ensure_ascii=False)
            if len(raw.encode("utf-8")) > self._max_bytes:
                body = json.dumps(data["payload"], ensure_ascii=False)
                allowance = max(64, (self._max_bytes - 1400) // 24)
                data["payload"] = {
                    "truncated": True,
                    "original_bytes": len(body.encode("utf-8")),
                    "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                    "preview_head": body[:allowance],
                    "preview_tail": body[-allowance:],
                }
                raw = json.dumps(data, ensure_ascii=False)
            try:
                self._stream.write(raw + "\n")
                self._stream.flush()
            except (OSError, ValueError):
                self._fail()
            return event.event_id

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                self._fail()
        if self.status == "active":
            self.status = "complete"


def read_events(path: Path) -> tuple[list[TraceEvent], bool]:
    """Read a complete prefix; only a torn last line may be ignored."""
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    events = []
    for index, line in enumerate(lines):
        try:
            events.append(TraceEvent.model_validate_json(line))
        except ValueError:
            if index != len(lines) - 1:
                raise
            return events, False
    return events, bool(events and events[-1].type == "run.finished")
