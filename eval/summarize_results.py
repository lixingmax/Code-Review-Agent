"""Compare complete official file_semantic metrics on the same frozen subset."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def summarize(metrics: dict[str, Any], sidecar: dict[str, Any]) -> dict[str, Any]:
    """Reject missing cases, judge failures and mismatched GT before reporting scores."""
    if metrics.get("ex_info", {}).get("score_mode") != "file_semantic":
        raise ValueError("Expected official file_semantic metrics")
    rows = metrics["eval_res"]
    cases = sidecar["cases"]
    ids = [r["instance_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(cases):
        raise ValueError(
            "Missing, duplicated or different cases; compare the complete frozen subset"
        )
    total, hits = Counter(), Counter()
    generated = matched_generated = expected = matched_gt = 0
    for row in rows:
        references = row["comments"]
        contexts = cases[row["instance_id"]]["contexts"]
        if len(references) != len(contexts):
            raise ValueError("Reference count does not match sidecar")
        frozen = cases[row["instance_id"]].get("references")
        if frozen is not None:
            actual = [
                {
                    "path": c["path"],
                    "text": c["note"],
                    "start_line": c["from_line"],
                    "end_line": c["to_line"],
                    "side": c.get("side"),
                }
                for c in references
            ]
            if actual != frozen:
                raise ValueError("Ground truth differs from frozen sidecar")
        expected += len(references)
        for reference, context in zip(references, contexts, strict=True):
            total[context] += 1
            if reference.get("file_semantic_match", False):
                hits[context] += 1
                matched_gt += 1
        generated_rows = row["generated_comments"]
        generated += len(generated_rows)
        covered: set[int] = set()
        for comment in generated_rows:
            reason = comment.get("judge_reason", "")
            if "评估过程出错" in reason or "[mock]" in reason.lower():
                raise ValueError("Judge failed or was mocked; metrics are not usable")
            matches = set(comment.get("matched_gt_indices", []))
            if any(type(i) is not int or not 0 <= i < len(references) for i in matches):
                raise ValueError("Invalid matched GT index")
            if matches - covered:
                matched_generated += 1
                covered.update(matches)
    precision = matched_generated / generated if generated else 0.0
    recall = matched_gt / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = metrics["summary"]
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tokens": summary["total_input_tokens"] + summary["total_output_tokens"],
        "seconds": summary["total_duration_seconds"] / len(rows) if rows else 0,
        "levels": {
            level: hits[level] / total[level] if total[level] else None
            for level in ["Diff Level", "File Level", "Repo Level"]
        },
    }


def comparison(baseline: dict[str, Any], full: dict[str, Any], sidecar: dict[str, Any]) -> str:
    lines = [
        "| 模式 | Precision | Recall | Balanced F1 | Diff 召回 | File 召回 | Repo 召回 | Token | 平均秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in [("baseline", baseline), ("full", full)]:
        result = summarize(metrics, sidecar)
        values = [f"{result[k]:.3f}" for k in ["precision", "recall", "f1"]]
        values.extend("N/A" if v is None else f"{v:.3f}" for v in result["levels"].values())
        lines.append(
            "| "
            + " | ".join([name, *values, str(result["tokens"]), f"{result['seconds']:.2f}"])
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    args = parser.parse_args()
    print(comparison(read(args.baseline), read(args.full), read(args.sidecar)))


if __name__ == "__main__":
    main()
