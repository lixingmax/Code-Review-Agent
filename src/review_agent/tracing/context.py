"""Context-local correlation without global run state or background writers."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

recorder: ContextVar[Any] = ContextVar("trace_recorder", default=None)
correlation: ContextVar[dict[str, Any] | None] = ContextVar("trace_correlation", default=None)


@contextmanager
def scope(**fields: Any) -> Iterator[None]:
    token = correlation.set({**(correlation.get() or {}), **fields})
    try:
        yield
    finally:
        correlation.reset(token)


def emit(kind: str, **payload: Any) -> str | None:
    sink = recorder.get()
    return sink.emit(kind, payload, **(correlation.get() or {})) if sink is not None else None
