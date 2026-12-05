"""Offline benchmark conversion, baseline isolation, export and score checks."""

import argparse
import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from review_agent.config import Settings
from review_agent.llm import LLMResponse, ToolCall, Usage
from review_agent.models import ReviewReport, RunStats

ROOT = Path(__file__).resolve().parents[1]


def module(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "eval" / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


runner = module("run_aacr_eval")
summary = module("summarize_results")


def record(repo: str = "org/repo", language: str = "Python") -> dict[str, Any]:
    return {
        "githubPrUrl": f"https://github.com/{repo}/pull/1",
        "project_main_language": language,
        "source_commit": "a" * 40,
        "target_commit": "b" * 40,
        "comments": [
            {
                "path": "app.py",
                "note": "bug",
                "from_line": 2,
                "to_line": 1,
                "side": "right",
                "context": "Repo Level",
            }
        ],
    }


def test_subset_schema_contexts_and_frozen_reuse(tmp_path: Path) -> None:
    source, output = tmp_path / "source.json", tmp_path / "subset.jsonl"
    runner.write_json(source, [record(), record("org/js", "JavaScript")])
    rows = runner.freeze_subset(source, output, 1)
    assert rows[0]["base_commit"] == "a" * 40
    assert rows[0]["head_commit"] == "b" * 40
    assert rows[0]["reference_comments"][0]["start_line"] == 1
    assert rows[0]["reference_comments"][0]["end_line"] == 2
    assert runner.read_json(output.with_suffix(".meta.json"))["cases"][rows[0]["instance_id"]][
        "contexts"
    ] == ["Repo Level"]
    assert runner.freeze_subset(source, output, 1) == rows
    runner.write_json(source, [record("org/other")])
    with pytest.raises(ValueError, match="Frozen"):
        runner.freeze_subset(source, output, 1)


def test_cache_fetches_objects_without_checkout(tmp_path: Path, monkeypatch: Any) -> None:
    calls = []

    def git(path: Path, *args: str) -> str:
        calls.append(args)
        if args[0] == "cat-file":
            raise subprocess.CalledProcessError(1, "git")
        return "ok"

    monkeypatch.setattr(runner, "git", git)
    case = {"repo": "org/repo", "base_commit": "a" * 40, "head_commit": "b" * 40}
    runner.prepare_repo(tmp_path, case)
    assert sum(c[0] == "fetch" for c in calls) == 2
    assert not any(c[0] in {"checkout", "reset", "clean"} for c in calls)
    with pytest.raises(ValueError):
        runner.prepare_repo(tmp_path, {**case, "repo": "../escape"})


async def test_baseline_one_call_has_only_diff_not_ground_truth(monkeypatch: Any) -> None:
    from review_agent.diff.parser import parse_diff

    files = parse_diff(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
    )
    monkeypatch.setattr(runner, "_prepare", lambda *args: (None, files, files, [], []))
    gateway = SimpleNamespace(
        complete=AsyncMock(
            return_value=LLMResponse(tool_calls=[ToolCall("report_findings", '{"comments":[]}')])
        ),
        usage=Usage(input_tokens=20, output_tokens=10, llm_calls=1),
        aclose=AsyncMock(),
    )
    monkeypatch.setattr(runner, "create_llm_gateway", lambda settings: gateway)
    result = await runner.baseline(
        Path("unused"),
        {"base_commit": "b", "head_commit": "h", "reference_comments": ["GROUND_TRUTH_SECRET"]},
        Settings(),
    )
    assert result.stats.total_tokens == 30
    assert gateway.complete.await_count == 1
    assert "GROUND_TRUTH_SECRET" not in str(gateway.complete.call_args)
    assert "file_read" not in str(gateway.complete.call_args)
    gateway.aclose.assert_awaited_once()


@pytest.mark.parametrize("failed", [False, True])
async def test_warnings_do_not_fail_export_but_errors_do(
    tmp_path: Path, monkeypatch: Any, failed: bool
) -> None:
    subset = tmp_path / "subset.jsonl"
    subset.write_text("{}", encoding="utf-8", errors="replace")
    args = argparse.Namespace(
        max_tokens_budget=20000,
        max_rounds=3,
        subset=subset,
        output=tmp_path / "out",
        mode="full",
        cache=tmp_path / "cache",
    )
    monkeypatch.setattr(runner, "load_config", lambda: Settings(llm_model="fake"))
    monkeypatch.setattr(runner, "prepare_repo", lambda *args: tmp_path)
    monkeypatch.setattr(
        runner,
        "review_local",
        AsyncMock(return_value=ReviewReport(stats=RunStats(
            warnings=["requests omitted"], errors=["failed"] if failed else []
        ))),
    )
    case = {"instance_id": "case", "base_commit": "base", "head_commit": "head"}
    assert await runner.run_cases([case], args) == int(failed)
    assert (args.output / "full/case.json").exists() == (not failed)
    assert (args.output / "full/case.error.json").exists() == failed
    report = runner.read_json(args.output / "full/case.report.json")
    assert report["stats"]["warnings"] == ["requests omitted"]


def metrics() -> dict[str, Any]:
    return {
        "ex_info": {"score_mode": "file_semantic"},
        "summary": {
            "total_input_tokens": 100,
            "total_output_tokens": 20,
            "total_duration_seconds": 4,
        },
        "eval_res": [
            {
                "instance_id": "case",
                "comments": [{"file_semantic_match": True}, {"file_semantic_match": False}],
                "generated_comments": [
                    {"matched_gt_indices": [0], "judge_reason": "source"},
                    {"matched_gt_indices": [0], "judge_reason": "duplicate"},
                ],
            }
        ],
    }


def test_official_metrics_duplicate_precision_and_stratified_recall() -> None:
    sidecar = {"cases": {"case": {"contexts": ["Repo Level", "Diff Level"]}}}
    values = summary.summarize(metrics(), sidecar)
    assert values["precision"] == 0.5 and values["recall"] == 0.5 and values["f1"] == 0.5
    assert values["levels"] == {"Repo Level": 1.0, "Diff Level": 0.0, "File Level": None}
    assert values["tokens"] == 120 and values["seconds"] == 4


@pytest.mark.parametrize("reason", ["评估过程出错: bad endpoint", "[mock] matched=[]"])
def test_summary_rejects_judge_errors_and_mock_results(reason: str) -> None:
    result = metrics()
    result["eval_res"][0]["generated_comments"][0]["judge_reason"] = reason
    with pytest.raises(ValueError, match="Judge"):
        summary.summarize(result, {"cases": {"case": {"contexts": ["Diff Level", "Repo Level"]}}})


def test_summary_rejects_partial_or_different_subsets() -> None:
    with pytest.raises(ValueError, match="cases"):
        summary.summarize(metrics(), {"cases": {"different-case": {"contexts": []}}})


def test_export_matches_official_ocr_shape() -> None:
    result = runner.ocr_result({"instance_id": "case"}, ReviewReport(), 1.5)
    assert result == {
        "instance_id": "case",
        "duration_seconds": 1.5,
        "review": {"comments": [], "summary": {"input_tokens": 0, "output_tokens": 0}},
    }


def test_same_case_id_with_different_ground_truth_is_rejected() -> None:
    result = metrics()
    for reference in result["eval_res"][0]["comments"]:
        reference.update(path="app.py", note="changed", from_line=1, to_line=1, side="right")
    frozen = {"path": "app.py", "text": "original", "start_line": 1, "end_line": 1, "side": "right"}
    sidecar = {
        "cases": {
            "case": {"contexts": ["Diff Level", "Repo Level"], "references": [frozen, frozen]}
        }
    }
    with pytest.raises(ValueError, match="Ground truth"):
        summary.summarize(result, sidecar)


async def test_resume_reuses_success_without_calling_review(
    tmp_path: Path, monkeypatch: Any
) -> None:
    subset = tmp_path / "subset.jsonl"
    subset.write_text("{}", encoding="utf-8", errors="replace")
    args = argparse.Namespace(
        max_tokens_budget=20000,
        max_rounds=3,
        subset=subset,
        output=tmp_path / "out",
        mode="full",
        cache=tmp_path / "cache",
    )
    monkeypatch.setattr(runner, "load_config", lambda: Settings(llm_model="fake"))
    prepare = lambda *args: tmp_path
    monkeypatch.setattr(runner, "prepare_repo", prepare)
    review = AsyncMock(return_value=ReviewReport())
    monkeypatch.setattr(runner, "review_local", review)
    assert (
        await runner.run_cases(
            [{"instance_id": "case", "base_commit": "b", "head_commit": "h"}], args
        )
        == 0
    )
    assert review.await_count == 1
    assert await runner.run_cases([{"instance_id": "case"}], args) == 0
    assert review.await_count == 1
    args.max_rounds = 4
    with pytest.raises(ValueError, match="settings changed"):
        await runner.run_cases([{"instance_id": "case"}], args)
