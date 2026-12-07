"""ADR 0005 offline tests: packaged prompt resources, single-pass rendering, hashes, and manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from review_agent.agents.reviewer import review_messages
from review_agent.config import Settings
from review_agent.models import CandidateComment, FileDiff, ReviewReport
from review_agent.prompts import (
    PROMPT_NAMES,
    PROMPT_SPECS,
    clear_prompt_cache,
    load_prompt,
    prompt_bundle_sha256,
    prompt_hashes,
    render_prompt,
    validate_all_prompts,
)
from review_agent.tracing.run import record_run


def test_all_registered_prompts_load_and_validate() -> None:
    hashes = validate_all_prompts()
    assert set(hashes) == set(PROMPT_NAMES) == set(PROMPT_SPECS)
    assert len(PROMPT_NAMES) == 10
    for name, expected_fields in PROMPT_SPECS.items():
        assert len(hashes[name]) == 64
        if not expected_fields:
            text = load_prompt(name)
            assert text.strip()
            assert not text.endswith("\n")
        else:
            with pytest.raises(ValueError, match="requires placeholders"):
                load_prompt(name)
            rendered = render_prompt(name, **{field: f"val_{field}" for field in expected_fields})
            for field in expected_fields:
                assert f"val_{field}" in rendered


@pytest.mark.parametrize(
    "bad_name",
    ["unknown_prompt", "../reviewer_system", "reviewer_system.md", "/etc/passwd", ""],
)
def test_unknown_or_traversal_prompt_names_are_rejected(bad_name: str) -> None:
    with pytest.raises(ValueError, match="Unknown prompt template"):
        load_prompt(bad_name)
    with pytest.raises(ValueError, match="Unknown prompt template"):
        render_prompt(bad_name)


def test_render_prompt_validates_missing_unexpected_and_type() -> None:
    with pytest.raises(ValueError, match="missing="):
        render_prompt("grouping_user")
    with pytest.raises(ValueError, match="unexpected="):
        render_prompt("grouping_user", file_list="[0] a.py", extra="nope")
    with pytest.raises(TypeError, match="must be str"):
        render_prompt("grouping_user", file_list=123)  # type: ignore[arg-type]


def test_single_pass_rendering_preserves_special_characters_and_crlf() -> None:
    tricky_patch = (
        "@@ -1 +1,4 @@\n"
        "+price = '$100 and ${other_changed_files} and ${extra_sections}'\n"
        "+fmt = '{brace}' + '\\\\n'\r\n"
        "+note = '中文注释 $HOME ${confirmed_findings}'\n"
    )
    diff = FileDiff(path="src/app.py", status="modified", raw_patch=tricky_patch)
    prior = CandidateComment(
        path="src/app.py",
        existing_code="price = '$100 and ${review_files}'",
        content="Check ${other_changed_files} handling in 中文路径",
        evidence="literal $VAR",
        severity="high",
        category="bug",
    )
    msgs = review_messages(
        [diff],
        {"src/app.py": diff, "src/other.py": FileDiff(path="src/other.py", status="modified", raw_patch="")},
        review_plan="1. [high] verify ${review_files} literally",
        prior_findings=[prior],
    )
    assert msgs[0]["role"] == "system" and "Favor precision over recall" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert tricky_patch in user
    assert "${other_changed_files}" in user
    assert "${extra_sections}" in user
    assert "${confirmed_findings}" in user
    assert "${review_files}" in user
    assert "### Review Plan\n1. [high] verify ${review_files} literally" in user
    assert "<confirmed_findings>" in user


def test_prompt_hash_changes_when_resource_changes_and_manifest_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_hashes = prompt_hashes()
    original_bundle = prompt_bundle_sha256()

    # Run trace manifest records prompt hashes without leaking secrets.
    settings = Settings(
        trace_dir=tmp_path / "traces",
        llm_api_key="sk-secret-prompt-test",
    )
    report = ReviewReport()
    with record_run(settings, report, repo="offline"):
        pass
    assert report.stats.trace_path is not None
    manifest_text = (Path(report.stats.trace_path) / "manifest.json").read_text(encoding="utf-8")
    assert "sk-secret-prompt-test" not in manifest_text
    manifest = json.loads(manifest_text)
    assert manifest["prompts_sha256"] == original_hashes
    assert manifest["prompt_bundle_sha256"] == original_bundle

    # Simulate a modified prompt resource and confirm hashes & bundle fingerprint change.
    class FakeResource:
        def __init__(self, text: str) -> None:
            self._text = text

        def is_file(self) -> bool:
            return True

        def read_text(self, encoding: str = "utf-8") -> str:
            return self._text

    import review_agent.prompts as prompts_mod

    real_files = prompts_mod.resources.files

    class FakeRoot:
        def __init__(self, wrapped: Any) -> None:
            self._wrapped = wrapped

        def joinpath(self, name: str) -> Any:
            if name == "grace_user.md":
                return FakeResource("Modified grace prompt for fingerprint test.\n")
            return self._wrapped.joinpath(name)

    monkeypatch.setattr(prompts_mod.resources, "files", lambda pkg: FakeRoot(real_files(pkg)))
    clear_prompt_cache()
    try:
        updated_hashes = prompt_hashes()
        updated_bundle = prompt_bundle_sha256()
        assert updated_hashes["grace_user"] != original_hashes["grace_user"]
        assert updated_bundle != original_bundle
    finally:
        monkeypatch.undo()
        clear_prompt_cache()
