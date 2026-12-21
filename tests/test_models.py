"""Task 1 contracts: all inputs are local fixtures, with no API calls."""

import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from review_agent.config import MCPServerConfig, Settings, load_config
from review_agent.models import (
    CandidateComment,
    DiffHunk,
    DiffLine,
    DroppedComment,
    FileDiff,
    ResolvedComment,
    ReviewReport,
    RunStats,
    SkippedFile,
    StaticFinding,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.upper().startswith("REVIEW_AGENT_") or key.upper() in {
            "LLM_API_KEY",
            "LLM_BASE_URL",
            "LLM_MODEL",
            "LLM_FAST_MODEL",
            "GITHUB_TOKEN",
        }:
            monkeypatch.delenv(key)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", errors="replace")


def candidate_data(**overrides: Any) -> dict[str, Any]:
    return {
        "id": "bug-1",
        "path": "src/app.py",
        "existing_code": "return value.name",
        "content": "value can be None",
        "severity": "high",
        "category": "bug",
        "evidence": "The caller passes None on a cache miss.",
        **overrides,
    }


def test_default_settings_need_no_credentials() -> None:
    settings = load_config(env_file=None)
    assert settings.llm_api_key is None
    assert settings.max_tokens_budget == 0
    assert settings.context_window == 128_000
    assert settings.max_completion_tokens == 8192
    assert settings.max_rounds == 12
    assert settings.max_concurrency == 4
    assert settings.mcp_servers == {}


def test_config_precedence_and_nested_merge(monkeypatch: pytest.MonkeyPatch) -> None:
    write_text(
        Path("review_agent.toml"),
        """
llm_model = "toml-model"
max_rounds = 5
max_concurrency = 2
[filters]
exclude = ["vendor/**"]
max_diff_chars = 1234
[mcp_servers.issues]
command = "python"
args = ["-m", "fake_server"]
allowed_tools = ["get_issue"]
""",
    )
    write_text(Path(".env"), "LLM_MODEL=dotenv-model\nREVIEW_AGENT_MAX_ROUNDS=7\n")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    monkeypatch.setenv("REVIEW_AGENT_FILTERS__MAX_DIFF_CHARS", "2000")
    settings = load_config()
    assert settings.llm_model == "env-model"
    assert settings.max_rounds == 7
    assert settings.max_concurrency == 2
    assert settings.filters.exclude == ["vendor/**"]
    assert settings.filters.max_diff_chars == 2000
    assert settings.mcp_servers["issues"].allowed_tools == ["get_issue"]
    monkeypatch.delenv("LLM_MODEL")
    assert load_config().llm_model == "dotenv-model"
    assert load_config(env_file=None).llm_model == "toml-model"


def test_explicit_config_and_missing_file(tmp_path: Path) -> None:
    config = tmp_path / "custom.toml"
    write_text(config, "max_rounds = 9\n")
    assert load_config(config, env_file=None).max_rounds == 9
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml", env_file=None)


def test_invalid_toml_is_not_silently_ignored() -> None:
    write_text(Path("review_agent.toml"), "max_rounds = [\n")
    with pytest.raises(ValueError):
        load_config(env_file=None)


def test_dotenv_decoding_replaces_invalid_bytes() -> None:
    Path(".env").write_bytes(b"# legacy Windows comment: \xff\r\nLLM_MODEL=offline-model\r\n")
    assert load_config().llm_model == "offline-model"


def test_templates_load_without_credentials() -> None:
    settings = load_config(
        PROJECT_ROOT / "review_agent.example.toml", env_file=PROJECT_ROOT / ".env.example"
    )
    assert settings.llm_api_key is None
    assert settings.github_token is None
    assert settings.llm_fast_model == ""
    assert settings.aux_model_options() == {}
    assert settings.filters.exclude == []
    assert settings.filters.skip_docs is True
    assert settings.filters.skip_tests is True


def test_fast_model_and_filter_toggles_load_from_env_and_toml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_text(
        Path("review_agent.toml"),
        'llm_fast_model = "toml-fast"\n[filters]\nskip_docs = false\nskip_tests = false\n',
    )
    toml_settings = load_config(env_file=None)
    assert toml_settings.llm_fast_model == "toml-fast"
    assert toml_settings.aux_model_options() == {"model": "toml-fast"}
    assert toml_settings.filters.skip_docs is False
    assert toml_settings.filters.skip_tests is False

    monkeypatch.setenv("LLM_FAST_MODEL", "env-fast")
    monkeypatch.setenv("REVIEW_AGENT_FILTERS__SKIP_DOCS", "true")
    env_settings = load_config(env_file=None)
    assert env_settings.llm_fast_model == "env-fast"
    assert env_settings.aux_model_options() == {"model": "env-fast"}
    assert env_settings.filters.skip_docs is True
    assert Settings(_env_file=None, llm_fast_model="   ").aux_model_options() == {}


def test_secrets_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "fake-key-for-unit-test")
    monkeypatch.setenv("GITHUB_TOKEN", "fake-github-for-unit-test")
    settings = load_config(env_file=None)
    assert settings.llm_api_key.get_secret_value() == "fake-key-for-unit-test"
    for secret in ("fake-key-for-unit-test", "fake-github-for-unit-test"):
        assert secret not in repr(settings)
        assert secret not in settings.model_dump_json()


@pytest.mark.parametrize(
    "field", ["max_rounds", "context_window", "max_concurrency"]
)
@pytest.mark.parametrize("value", [0, -1])
def test_nonpositive_limits_rejected(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_negative_token_budget_rejected_while_zero_means_unlimited() -> None:
    assert Settings(_env_file=None, max_tokens_budget=0).max_tokens_budget == 0
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_tokens_budget=-1)


def test_unknown_options_cannot_disable_safety() -> None:
    write_text(Path("review_agent.toml"), "[filters]\nallow_sensitive_files = true\n")
    with pytest.raises(ValidationError):
        load_config(env_file=None)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"command": " "},
        {"command": "python", "url": "https://example.com/mcp"},
        {"transport": "streamable_http"},
        {"transport": "streamable_http", "url": "https://example.com", "args": ["-m"]},
        {"command": "python", "timeout_seconds": 16},
    ],
)
def test_invalid_mcp_connections_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MCPServerConfig(**data)


def test_valid_mcp_transports_and_safe_allowlist() -> None:
    stdio = MCPServerConfig(command="python", env={"TOKEN": "fake-secret"})
    remote = MCPServerConfig(transport="streamable_http", url="https://example.com/mcp")
    assert stdio.allowed_tools == []
    assert "fake-secret" not in stdio.model_dump_json()
    assert remote.command is None


def test_report_round_trip_and_diff_contracts() -> None:
    line = DiffLine(type="added", content="return value.name\r", new_line=2)
    diff = FileDiff(
        path="src\\app.py",
        status="modified",
        insertions=1,
        hunks=[DiffHunk(old_start=1, old_count=0, new_start=2, new_count=1, lines=[line])],
    )
    assert diff.path == "src/app.py"
    assert diff.hunks[0].lines[0].content == "return value.name"
    assert FileDiff.model_validate_json(diff.model_dump_json()) == diff
    finding = StaticFinding(
        tool="ruff", path="src/app.py", line=2, rule_id="F821", message="undefined", severity="high"
    )
    assert StaticFinding.model_validate_json(finding.model_dump_json()) == finding
    candidate = CandidateComment(**candidate_data())
    assert CandidateComment.model_validate_json(candidate.model_dump_json()) == candidate
    resolved = ResolvedComment(
        **candidate.model_dump(), start_line=2, end_line=2, resolution_stage="hunk_new"
    )
    report = ReviewReport(
        comments=[resolved],
        dropped_comments=[
            DroppedComment(comment=resolved, reason="nitpick_only", reasoning="style")
        ],
        skipped_files=[SkippedFile(path=".env", reason="sensitive path")],
        stats=RunStats(input_tokens=10, output_tokens=5, group_rounds={"group-1": 2}),
    )
    assert report.stats.total_tokens == 15
    assert ReviewReport.model_validate_json(report.model_dump_json()) == report


def test_candidates_cannot_supply_line_numbers() -> None:
    with pytest.raises(ValidationError):
        CandidateComment(**candidate_data(start_line=2, end_line=2))
    assert "start_line" not in CandidateComment.model_json_schema()["properties"]


@pytest.mark.parametrize(
    "data",
    [
        {"start_line": 2},
        {"start_line": 2, "end_line": 2},
        {"resolution_stage": "full_file"},
        {"resolution_stage": "hunk_new", "start_line": 3, "end_line": 2},
        {"resolution_stage": "hunk_new", "start_line": 0, "end_line": 2},
        {"suggestion_valid": True, "suggestion_code": "return 1"},
        {"resolution_stage": "hunk_new", "start_line": 2, "end_line": 2, "suggestion_valid": True},
    ],
)
def test_inconsistent_resolved_comments_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ResolvedComment(**candidate_data(**data))


def test_unresolved_and_deletion_suggestions_are_representable() -> None:
    assert ResolvedComment(**candidate_data()).start_line is None
    deletion = ResolvedComment(
        **candidate_data(suggestion_code=""),
        start_line=2,
        end_line=2,
        resolution_stage="full_file",
        suggestion_valid=True,
    )
    assert deletion.suggestion_valid


@pytest.mark.parametrize(
    "path",
    [
        "../secret",
        "src/../../secret",
        "src\\..\\secret",
        "/etc/passwd",
        "C:\\secret",
        "C:secret",
        "\\\\server\\share",
        "",
        ".",
        "bad\x00path",
    ],
)
def test_unsafe_paths_rejected(path: str) -> None:
    with pytest.raises(ValidationError):
        CandidateComment(**candidate_data(path=path))


def test_mutable_defaults_and_unique_ids() -> None:
    first, second = ReviewReport(), ReviewReport()
    first.stats.errors.append("group failed")
    first.skipped_files.append(SkippedFile(path="a.lock", reason="lockfile"))
    assert second.stats.errors == [] and second.skipped_files == []
    data = candidate_data()
    del data["id"]
    assert CandidateComment(**data).id != CandidateComment(**data).id


@pytest.mark.parametrize(
    "data",
    [
        {"input_tokens": -1},
        {"duration_seconds": -1},
        {"duration_seconds": float("nan")},
        {"group_rounds": {"group-1": -1}},
    ],
)
def test_invalid_statistics_rejected(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RunStats(**data)
