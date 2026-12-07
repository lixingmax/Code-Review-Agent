"""Human-readable live progress output attached to tracing events."""

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from review_agent.tracing.context import progress_listener


def _human_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _format_tool_args(name: str, args: dict[str, Any]) -> str:
    if not isinstance(args, dict):
        return ""
    parts: list[str] = []
    if name in {"file_read", "file_read_diff"}:
        if args.get("path"):
            parts.append(f"path={args['path']}")
        if args.get("start_line") is not None and args.get("end_line") is not None:
            parts.append(f"lines={args['start_line']}-{args['end_line']}")
        if args.get("side") == "old":
            parts.append("side=old")
    elif name == "code_search":
        if args.get("query"):
            q = str(args["query"]).replace("\n", " ")[:48]
            parts.append(f"query={q!r}")
        if args.get("path_prefix"):
            parts.append(f"in={args['path_prefix']}")
        if args.get("file_patterns"):
            parts.append(f"patterns={args['file_patterns']}")
        if args.get("mode") == "regex":
            parts.append("regex")
    elif name == "file_find":
        if args.get("pattern"):
            parts.append(f"pattern={str(args['pattern'])[:48]!r}")
    elif name == "submit_comment":
        comments = args.get("comments")
        if isinstance(comments, list):
            parts.append(f"({len(comments)} finding(s))")
    elif name == "task_done":
        return ""
    else:
        for key, value in list(args.items())[:3]:
            parts.append(f"{key}={str(value)[:32]}")
    return (" " + " ".join(parts)) if parts else ""


def _prefix(fields: dict[str, Any]) -> str:
    group = fields.get("group_id")
    pass_id = fields.get("pass_id")
    if group and pass_id is not None:
        return f"[{group} | Pass {pass_id}]"
    if group:
        return f"[{group}]"
    return "[review]"


def _default_write(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


@contextmanager
def live_progress(write: Callable[[str], None] | None = None) -> Iterator[None]:
    """Stream clean, Alibaba-style stage/round/tool progress lines during a review run."""
    emit_line = write or _default_write
    rounds: dict[tuple[Any, Any], int] = {}
    pass_tokens: dict[tuple[Any, Any], int] = {}
    tool_starts: dict[tuple[Any, Any, str], list[float]] = {}
    plan_starts: dict[Any, float] = {}

    def on_event(kind: str, payload: dict[str, Any], fields: dict[str, Any]) -> None:
        group = fields.get("group_id")
        pass_id = fields.get("pass_id")
        key = (group, pass_id)
        tag = _prefix(fields)

        if kind == "run.prepared":
            paths = payload.get("paths") or []
            preview = ", ".join(str(p) for p in paths[:3])
            if len(paths) > 3:
                preview += f" (+{len(paths) - 3} more)"
            emit_line(f"[review] {len(paths)} file(s) changed: {preview}")
        elif kind == "grouping.finished":
            groups = payload.get("groups") or []
            emit_line(f"[review] Grouped into {len(groups)} group(s):")
            for idx, items in enumerate(groups, 1):
                names = ", ".join(Path(str(p)).name for p in items[:5])
                if len(items) > 5:
                    names += f" (+{len(items) - 5})"
                emit_line(f"[review]   group-{idx} ({len(items)} file(s)): {names}")
        elif kind == "plan.started":
            plan_starts[group] = time.monotonic()
            paths = payload.get("paths") or []
            emit_line(f"{tag} Planning review risks ({len(paths)} file(s))...")
        elif kind == "plan.result":
            elapsed = time.monotonic() - plan_starts.pop(group, time.monotonic())
            emit_line(f"{tag} Plan ready ({elapsed:.1f}s)")
        elif kind == "plan.failed":
            plan_starts.pop(group, None)
            emit_line(f"{tag} Plan failed ({payload.get('reason', 'error')}); continuing")
        elif kind == "pass.started":
            rounds[key] = 0
            pass_tokens[key] = 0
            prior = len(payload.get("prior_findings") or [])
            allowance = payload.get("allowance")
            budget_text = "unlimited" if not allowance else f"{_human_tokens(int(allowance))} tok"
            extra = f", {prior} prior finding(s)" if prior else ""
            emit_line(f"{tag} Started (budget: {budget_text}{extra})")
        elif kind == "llm.attempt.finished" and payload.get("status") != "success":
            emit_line(
                f"{tag} Retry/error: attempt #{payload.get('attempt', 1)} "
                f"{payload.get('status')} ({payload.get('category', 'error')})"
            )
        elif kind == "llm.response" and pass_id is not None:
            tool_calls = payload.get("tool_calls") or []
            tool_names = {str((c.get("function") or {}).get("name") or "") for c in tool_calls}
            step_tok = int(payload.get("input_tokens") or 0) + int(payload.get("output_tokens") or 0)
            pass_tokens[key] = pass_tokens.get(key, 0) + step_tok
            sec = float(payload.get("duration_ms") or 0.0) / 1000.0
            if tool_names & {"approve_all_comments", "submit_critic_review"}:
                emit_line(f"{tag} Critic responded ({sec:.1f}s, +{_human_tokens(step_tok)} tok)")
            else:
                rounds[key] = rounds.get(key, 0) + 1
                emit_line(
                    f"{tag} Round {rounds[key]} "
                    f"({sec:.1f}s, +{_human_tokens(step_tok)}, pass {_human_tokens(pass_tokens[key])} tok)"
                )
        elif kind == "tool.started":
            name = str(payload.get("name") or "tool")
            tool_starts.setdefault((group, pass_id, name), []).append(time.monotonic())
            arg_text = _format_tool_args(name, payload.get("arguments") or {})
            emit_line(f"{tag}   > {name}{arg_text}")
        elif kind == "tool.finished":
            name = str(payload.get("name") or "tool")
            stack = tool_starts.get((group, pass_id, name))
            ms = int((time.monotonic() - stack.pop(0)) * 1000) if stack else 0
            emit_line(f"{tag}   ok {name} ({ms}ms)")
        elif kind == "tool.deduplicated":
            name = str(payload.get("name") or "tool")
            emit_line(f"{tag}   skip {name} (already read earlier)")
        elif kind == "finding.submitted":
            finding = payload.get("finding") or {}
            path = str(finding.get("path") or "")
            sev = str(finding.get("severity") or "?")
            summary = " ".join(str(finding.get("content") or "").split())[:90]
            tail = f": {summary}" if summary else ""
            emit_line(f"{tag}     + [{sev}] {path}{tail}")
        elif kind == "finding.dropped":
            emit_line(f"{tag}     - Critic dropped 1 finding ({payload.get('reason', 'invalid')})")
        elif kind == "compression.finished":
            if payload.get("accepted"):
                before = _human_tokens(int(payload.get("input_tokens") or 0))
                after = _human_tokens(int(payload.get("compact_tokens") or 0))
                emit_line(f"{tag} Compressed context: {before} -> {after} tok")
            else:
                emit_line(f"{tag} Compression skipped ({payload.get('reason', 'rejected')})")
        elif kind == "critic.approved_all":
            count = len(payload.get("finding_ids") or [])
            emit_line(f"{tag} Critic: approved all {count} finding(s)")
        elif kind == "critic.skipped":
            emit_line(f"{tag} Critic skipped ({payload.get('reason', 'skipped')})")
        elif kind == "critic.failed":
            emit_line(f"{tag} Critic failed ({payload.get('reason', 'error')}); kept findings")
        elif kind == "pass.finished":
            reason = payload.get("loop_stop_reason") or payload.get("reason")
            tok = _human_tokens(int(payload.get("tokens") or 0))
            emit_line(
                f"{tag} Finished ({reason}): +{payload.get('new_findings', 0)} finding(s), "
                f"{payload.get('rounds', 0)} round(s), {tok} tok"
            )
        elif kind == "run.finished":
            tok = _human_tokens(int(payload.get("tokens") or 0))
            emit_line(
                f"[review] Done ({payload.get('status')}): "
                f"{payload.get('findings', 0)} finding(s), {tok} tok"
            )

    token = progress_listener.set(on_event)
    try:
        yield
    finally:
        progress_listener.reset(token)
