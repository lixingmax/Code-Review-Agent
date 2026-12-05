"""Stable event envelope; payloads are event-specific, sanitized snapshots."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TraceEvent(BaseModel):
    schema_version: int = 1
    run_id: str
    event_id: str
    seq: int = Field(ge=1)
    timestamp_utc: datetime
    elapsed_ms: float
    type: str
    group_id: str | None = None
    pass_id: int | None = None
    request_id: str | None = None
    parent_event_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
