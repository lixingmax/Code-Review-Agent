"""Compact live per-round progress formatter attached to tracing events."""

import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from review_agent.tracing.context import progress_listener


def _short_arg(name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        return name
    if not isinstance(args, dict):
        return name
    if name in {"file_read", "file_read_diff"} and args.get("path"):
        base = Path(str(args["path"])).name
        start, end = args.get("start_line"), args.get("end_line")
        span = f":{start}-{end}" if start is not None and end is not None else ""
        return f"{name}({base}{span})"
    if name == "code_search" and args.get("query"):
        query = str(args["query"]).replace("\n", " ")[:28]
        return f"{name}({query!r})"
    if name == "file_find" and args.get("pattern"):
        return f"{name}({str(args['pattern'])[:28]!r})"
    if name == "submit_comment" and isinstance(args.get("comments"), list):
        return f"submit_comment({len(args['comments'])})"
    return name


def _format_tools(tool_calls: list[dict[str, Any]]) -> str:
    if not tool_calls:
        return "text_reply"
    parts: list[str] = []
    for call in tool_calls[:4]:
        fn = call.get("function") or {}
        parts.append(_short_arg(str(fn.get("name") or "tool"), str(fn.get("arguments") or "")))
    if len(tool_calls) > 4:
        parts.append(f"+{len(tool_calls) - 4} more")
    return ", ".join(parts)


def _prefix(fields: dict[str, Any]) -> str:
    group = fields.get("group_id")
    pass_id = fields.get("pass_id")
    if group and pass_id is not None:
        return f"[{group} | P{pass_id}]"
    if group:
        return f"[{group}]"
    return "[review]"


def _default_write(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


@contextmanager
def live_progress(write: Callable[[str], None] | None = None) -> Iterator[None]:
    """Stream concise pass/round/tool/critic progress lines during a review run."""
    emit_line = write or _default_write
    rounds: dict[tuple[Any, Any], int] = {}
    pass_tokens: dict[tuple[Any, Any], int] = {}

    def on_event(kind: str, payload: dict[str, Any], fields: dict[str, Any]) -> None:
        key = (fields.get("group_id"), fields.get("pass_id"))
        tag = _prefix(fields)
        if kind == "run.prepared":
            paths = payload.get("paths") or []
            preview = ", ".join(Path(str(p)).name for p in paths[:4])
            if len(paths) > 4:
                preview += f" (+{len(paths) - 4})"
            emit_line(f"[review] Prepared {len(paths)} file(s): {preview}")
        elif kind == "grouping.finished":
            groups = payload.get("groups") or []
            emit_line(f"[review] Grouped into {len(groups)} group(s)")
        elif kind == "plan.started":
            paths = payload.get("paths") or []
            emit_line(f"{tag} Planning risks for {len(paths)} file(s)...")
        elif kind == "pass.started":
            rounds[key] = 0
            pass_tokens[key] = 0
            prior = len(payload.get("prior_findings") or [])
            extra = f", prior={prior}" if prior else ""
            allowance = payload.get("allowance")
            budget_text = "unlimited" if not allowance else f"{allowance:,} tok"
            emit_line(f"{tag} Pass started (budget={budget_text}{extra})")
        elif kind == "llm.attempt.finished" and payload.get("status") != "success":
            emit_line(
                f"{tag} LLM attempt #{payload.get('attempt', 1)} {payload.get('status')} "
                f"({payload.get('category', 'error')})"
            )
        elif kind == "llm.response" and fields.get("pass_id") is not None:
            tool_calls = payload.get("tool_calls") or []
            tool_names = {str((c.get("function") or {}).get("name") or "") for c in tool_calls}
            inp = int(payload.get("input_tokens") or 0)
            out = int(payload.get("output_tokens") or 0)
            pass_tokens[key] = pass_tokens.get(key, 0) + inp + out
            sec = float(payload.get("duration_ms") or 0.0) / 1000.0
            action = _format_tools(tool_calls)
            if tool_names & {"approve_all_comments", "submit_critic_review"}:
                label = "Critic"
            else:
                rounds[key] = rounds.get(key, 0) + 1
                label = f"R{rounds[key]:02d}"
            emit_line(
                f"{tag} {label} | {action} | in={inp:,} out={out:,} "
                f"(pass={pass_tokens[key]:,}) | {sec:.1f}s"
            )
        elif kind == "finding.submitted":
            finding = payload.get("finding") or {}
            path = Path(str(finding.get("path") or "")).name
            emit_line(f"{tag}   + submitted [{finding.get('severity', '?')}] {path}")
        elif kind == "compression.finished":
            if payload.get("accepted"):
                emit_line(
                    f"{tag} Context compressed: "
                    f"{payload.get('input_tokens', 0):,} -> {payload.get('compact_tokens', 0):,} tok"
                )
            else:
                emit_line(f"{tag} Compression skipped ({payload.get('reason', 'rejected')})")
        elif kind == "critic.approved_all":
            count = len(payload.get("finding_ids") or [])
            emit_line(f"{tag} Critic approved all {count} finding(s)")
        elif kind == "critic.skipped":
            emit_line(f"{tag} Critic skipped ({payload.get('reason', 'skipped')})")
        elif kind == "critic.failed":
            emit_line(f"{tag} Critic failed ({payload.get('reason', 'error')}); kept findings")
        elif kind == "pass.finished":
            emit_line(
                f"{tag} Pass finished ({payload.get('loop_stop_reason', payload.get('reason'))}): "
                f"+{payload.get('new_findings', 0)} findings, "
                f"{payload.get('rounds', 0)} rounds, {payload.get('tokens', 0):,} tok"
            )
        elif kind == "run.finished":
            emit_line(
                f"[review] Done ({payload.get('status')}): "
                f"{payload.get('findings', 0)} finding(s), {payload.get('tokens', 0):,} tok"
            )

    token = progress_listener.set(on_event)
    try:
        yield
    finally:
        progress_listener.reset(token)
