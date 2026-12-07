"""Offline tests for human-readable live progress streaming."""

from review_agent.tracing.context import emit, scope
from review_agent.tracing.progress import live_progress


def test_live_progress_formats_groups_rounds_tools_findings_and_critic() -> None:
    lines: list[str] = []
    with live_progress(write=lines.append):
        emit("run.prepared", paths=["pkg/a.py", "pkg/b.py"])
        emit("grouping.finished", groups=[["pkg/a.py", "pkg/b.py"]])
        with scope(group_id="group-1"):
            emit("plan.started", paths=["pkg/a.py", "pkg/b.py"])
            emit("plan.result", plan="Summary: check lock", truncated=False)
            with scope(pass_id=1):
                emit("pass.started", allowance=None, prior_findings=[])
                emit(
                    "llm.response",
                    input_tokens=3500,
                    output_tokens=220,
                    duration_ms=2150.0,
                    tool_calls=[{"function": {"name": "file_read", "arguments": "{}"}}],
                )
                emit(
                    "tool.started",
                    name="file_read",
                    arguments={"path": "pkg/a.py", "start_line": 1, "end_line": 40},
                )
                emit("tool.finished", name="file_read", result="ok")
                emit("tool.deduplicated", name="file_read")
                emit(
                    "finding.submitted",
                    finding={
                        "path": "pkg/a.py",
                        "severity": "critical",
                        "content": "Re-entrant asyncio.Lock deadlocks get_result.",
                    },
                )
                emit(
                    "llm.response",
                    input_tokens=2000,
                    output_tokens=300,
                    duration_ms=3400.0,
                    tool_calls=[{"function": {"name": "approve_all_comments", "arguments": "{}"}}],
                )
                emit("critic.approved_all", finding_ids=["f1"])
                emit(
                    "pass.finished",
                    loop_stop_reason="task_done",
                    new_findings=1,
                    rounds=1,
                    tokens=6020,
                )
            with scope(pass_id=2):
                emit("pass.started", allowance=400000, prior_findings=["f1"])
                emit("llm.attempt.finished", attempt=1, status="failed", category="timeout")
                emit("finding.dropped", reason="false_positive", reasoning="not in code")
                emit("critic.skipped", reason="insufficient_context")
                emit(
                    "pass.finished",
                    loop_stop_reason="task_done",
                    new_findings=0,
                    rounds=1,
                    tokens=1200,
                )
        emit("run.finished", status="complete", findings=1, tokens=7220)

    joined = "\n".join(lines)
    assert "[review] 2 file(s) changed: pkg/a.py, pkg/b.py" in joined
    assert "[review]   group-1 (2 file(s)): a.py, b.py" in joined
    assert "[group-1] Planning review risks (2 file(s))..." in joined
    assert "[group-1] Plan ready (" in joined
    assert "[group-1 | Pass 1] Started (budget: unlimited)" in joined
    assert "[group-1 | Pass 1] Round 1 (2.1s, +3.7k, pass 3.7k tok)" in joined
    assert "[group-1 | Pass 1]   > file_read path=pkg/a.py lines=1-40" in joined
    assert "[group-1 | Pass 1]   ok file_read (" in joined
    assert "[group-1 | Pass 1]   skip file_read (already read earlier)" in joined
    assert (
        "[group-1 | Pass 1]     + [critical] pkg/a.py: Re-entrant asyncio.Lock deadlocks get_result."
    ) in joined
    assert "[group-1 | Pass 1] Critic responded (3.4s, +2.3k tok)" in joined
    assert "[group-1 | Pass 1] Critic: approved all 1 finding(s)" in joined
    assert "[group-1 | Pass 1] Finished (task_done): +1 finding(s), 1 round(s), 6.0k tok" in joined
    assert "[group-1 | Pass 2] Started (budget: 400.0k tok, 1 prior finding(s))" in joined
    assert "[group-1 | Pass 2] Retry/error: attempt #1 failed (timeout)" in joined
    assert "[group-1 | Pass 2]     - Critic dropped 1 finding (false_positive)" in joined
    assert "[group-1 | Pass 2] Critic skipped (insufficient_context)" in joined
    assert "[review] Done (complete): 1 finding(s), 7.2k tok" in joined


def test_live_progress_isolates_writer_errors() -> None:
    def broken(_: str) -> None:
        raise OSError("broken pipe")

    with live_progress(write=broken):
        assert emit("run.prepared", paths=["a.py"]) is None
