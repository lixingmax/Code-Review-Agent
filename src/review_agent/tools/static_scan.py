"""Optional static hints from source text; never execute or import reviewed code."""

import json
import logging
import os
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path

from review_agent.models import FileDiff, StaticFinding

logger = logging.getLogger(__name__)


def scan_files(files: list[FileDiff]) -> list[StaticFinding]:
    findings: list[StaticFinding] = []
    # Absolute paths in this Python environment avoid Windows resolving a PR's ruff.exe.
    executables = {
        name: shutil.which(
            str(Path(sysconfig.get_path("scripts")) / (name + (".exe" if os.name == "nt" else "")))
        )
        for name in ("ruff", "bandit")
    }
    for name, executable in executables.items():
        if executable is None:
            logger.info("Optional static scanner unavailable: %s", name)
    # Neutral cwd prevents discovery of an untrusted repository's tool configuration.
    with tempfile.TemporaryDirectory(prefix="review-agent-scan-") as directory:
        for file in files:
            if (
                not file.path.endswith(".py")
                or file.new_content is None
                or file.status == "deleted"
            ):
                continue
            changed = {
                line.new_line
                for hunk in file.hunks
                for line in hunk.lines
                if line.type == "added" and line.new_line is not None
            }
            if not changed:
                changed = {max(1, hunk.new_start) for hunk in file.hunks}
            for tool, executable in executables.items():
                if executable is None:
                    continue
                args = (
                    [
                        "check",
                        "--isolated",
                        "--no-cache",
                        "--output-format",
                        "json",
                        "--stdin-filename",
                        "reviewed.py",
                        "-",
                    ]
                    if tool == "ruff"
                    else ["-f", "json", "-"]
                )
                try:
                    result = subprocess.run(
                        [executable, *args],
                        input=file.new_content,
                        cwd=Path(directory),
                        capture_output=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=10,
                        check=False,
                    )
                    if result.returncode not in (0, 1):
                        logger.warning("Static scanner failed: %s", tool)
                        continue
                    payload = json.loads(result.stdout)
                    rows = payload if tool == "ruff" else payload.get("results", [])
                    for row in rows:
                        line = row["location"]["row"] if tool == "ruff" else row["line_number"]
                        if not isinstance(line, int) or line < 1:
                            continue
                        if not any(abs(line - number) <= 3 for number in changed):
                            continue
                        severity = {"HIGH": "high", "MEDIUM": "medium"}.get(
                            row.get("issue_severity", ""), "low"
                        )
                        findings.append(
                            StaticFinding(
                                tool=tool,
                                path=file.path,
                                line=line,
                                rule_id=str(row.get("code") or row.get("test_id") or "unknown"),
                                message=str(row.get("message") or row.get("issue_text") or "")[
                                    :2000
                                ],
                                severity=severity,
                            )
                        )
                        if len(findings) >= 100:
                            return findings
                except (
                    OSError,
                    subprocess.SubprocessError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                ):
                    logger.warning("Static scanner unavailable or invalid output: %s", tool)
    return findings
