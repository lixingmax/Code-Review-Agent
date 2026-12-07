"""Run lifetime, immutable source fingerprints and explicit recorder health."""

import asyncio
import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from review_agent.config import Settings
from review_agent.models import ReviewReport
from review_agent.prompts import prompt_bundle_sha256, validate_all_prompts
from review_agent.tracing.context import emit, recorder
from review_agent.tracing.recorder import TraceRecorder

logger = logging.getLogger(__name__)


@contextmanager
def record_run(settings: Settings, report: ReviewReport, **inputs: Any) -> Iterator[None]:
    secrets = [s.get_secret_value() for s in (settings.llm_api_key, settings.github_token) if s]
    secrets += [
        s.get_secret_value()
        for server in settings.mcp_servers.values()
        for s in server.env.values()
    ]
    sink = TraceRecorder(
        settings.trace_dir if settings.trace_enabled else None,
        secrets=secrets,
        max_bytes=settings.trace_max_event_bytes,
    )
    token = recorder.set(sink)
    report.stats.trace_path = str(sink.path) if sink.path else None
    status = "complete"
    try:
        prompts_sha = validate_all_prompts()
        bundle_sha = prompt_bundle_sha256()
        sources = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__).parents[1] / "agents").glob("*.py")
        }
        source_root = Path(__file__).parents[1]
        engine = hashlib.sha256(
            b"".join(
                p.relative_to(source_root).as_posix().encode("utf-8") + p.read_bytes()
                for p in sorted(source_root.rglob("*.py"))
            )
            + bundle_sha.encode("utf-8")
        ).hexdigest()
        sink.write_file(
            "manifest.json",
            {
                "schema_version": 1,
                "run_id": sink.run_id,
                "inputs": inputs,
                "settings": settings.model_dump(
                    mode="json", exclude={"llm_api_key", "github_token", "mcp_servers"}
                ),
                "engine_sha256": engine,
                "prompt_bundle_sha256": bundle_sha,
                "prompts_sha256": prompts_sha,
                "agent_source_sha256": sources,
            },
        )
        emit("run.started", inputs=inputs)
        yield
    except asyncio.CancelledError:
        status = "cancelled"
        emit("run.cancelled")
        raise
    except BaseException as exc:
        status = "failed"
        emit("run.error", category=type(exc).__name__)
        raise
    finally:
        for warning in report.stats.warnings:
            emit("warning", message=warning)
        for error in report.stats.errors:
            emit("error", message=error)
        emit(
            "run.finished",
            status="incomplete" if report.stats.errors and status == "complete" else status,
            tokens=report.stats.total_tokens,
            findings=len(report.comments),
        )
        report.stats.trace_status = "complete" if sink.status == "active" else sink.status
        sink.write_file("report.json", report.model_dump(mode="json"))
        sink.close()
        report.stats.trace_status = sink.status
        report.stats.warnings.extend(w for w in sink.warnings if w not in report.stats.warnings)
        recorder.reset(token)
