"""Offline tests for live per-round progress streaming."""

from review_agent.tracing.context import emit, scope
from review_agent.tracing.progress import live_progress


def test_live_progress_formats_passes_rounds_tools_and_critic() -> None:
    lines: list[str] = []
    with live_progress(write=lines.append):
        emit("run.prepared", paths=["pkg/a.py", "pkg/b.py"])
        emit("grouping.finished", groups=[["pkg/a.py", "pkg/b.py"]])
        with scope(group_id="group-1"):
            emit("plan.started", paths=["pkg/a.py", "pkg/b.py"])
            with scope(pass_id=1):
                emit("pass.started", allowance=400000, prior_findings=[])
                emit(
                    "llm.response",
                    input_tokens=3500,
                    output_tokens=220,
                    duration_ms=2150.0,
                    tool_calls=[
                        {
                            "function": {
                                "name": "file_read",
                                "arguments": '{"path":"pkg/a.py","start_line":1,"end_line":40}',
                            }
                        },
                        {
                            "function": {
                                "name": "code_search",
                                "arguments": '{"query":"_lock"}',
                            }
                        },
                    ],
                )
                emit(
                    "finding.submitted",
                    finding={"path": "pkg/a.py", "severity": "critical"},
                )
                emit("critic.approved_all", finding_ids=["f1"])
                emit(
                    "pass.finished",
                    loop_stop_reason="task_done",
                    new_findings=1,
                    rounds=1,
                    tokens=3720,
                )
            with scope(pass_id=2):
                emit("pass.started", allowance=396280, prior_findings=["f1"])
                emit("llm.attempt.finished", attempt=1, status="failed", category="timeout")
                emit("critic.skipped", reason="insufficient_budget")
                emit(
                    "pass.finished",
                    loop_stop_reason="budget_limit",
                    new_findings=0,
                    rounds=1,
                    tokens=1200,
                )
        emit("run.finished", status="complete", findings=1, tokens=4920)

    joined = "\n".join(lines)
    assert "[review] Prepared 2 file(s): a.py, b.py" in joined
    assert "[review] Grouped into 1 group(s)" in joined
    assert "[group-1 | P1] Pass started (budget=400,000 tok)" in joined
    assert (
        "[group-1 | P1] R01 | file_read(a.py:1-40), code_search('_lock') | "
        "in=3,500 out=220 (pass=3,720) | 2.1s"
    ) in joined
    assert "[group-1 | P1]   + submitted [critical] a.py" in joined
    assert "[group-1 | P1] Critic approved all 1 finding(s)" in joined
    assert "[group-1 | P1] Pass finished (task_done): +1 findings, 1 rounds, 3,720 tok" in joined
    assert "[group-1 | P2] Pass started (budget=396,280 tok, prior=1)" in joined
    assert "[group-1 | P2] LLM attempt #1 failed (timeout)" in joined
    assert "[group-1 | P2] Critic skipped (insufficient_budget)" in joined
    assert "[review] Done (complete): 1 finding(s), 4,920 tok" in joined


def test_live_progress_isolates_writer_errors() -> None:
    def broken(_: str) -> None:
        raise OSError("broken pipe")

    with live_progress(write=broken):
        assert emit("run.prepared", paths=["a.py"]) is None
