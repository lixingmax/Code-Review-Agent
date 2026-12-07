"""Context-local correlation without global run state or background writers."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any

ProgressCallback = Callable[[str, dict[str, Any], dict[str, Any]], None]

recorder: ContextVar[Any] = ContextVar("trace_recorder", default=None)
correlation: ContextVar[dict[str, Any] | None] = ContextVar("trace_correlation", default=None)
progress_listener: ContextVar[ProgressCallback | None] = ContextVar(
    "trace_progress_listener", default=None
)


@contextmanager
def scope(**fields: Any) -> Iterator[None]:
    token = correlation.set({**(correlation.get() or {}), **fields})
    try:
        yield
    finally:
        correlation.reset(token)


def emit(kind: str, **payload: Any) -> str | None:
    fields = correlation.get() or {}
    callback = progress_listener.get()
    if callback is not None:
        with suppress(Exception):
            callback(kind, payload, fields)
    sink = recorder.get()
    return sink.emit(kind, payload, **fields) if sink is not None else None
