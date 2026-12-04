"""Deterministic overlap filtering; unresolved or different-shaped ranges survive."""

from review_agent.models import ResolvedComment

_SEVERITY = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def overlaps(first: ResolvedComment, second: ResolvedComment) -> bool:
    if first.path != second.path or first.start_line is None or second.start_line is None:
        return False
    assert first.end_line is not None and second.end_line is not None
    single_first = first.start_line == first.end_line
    single_second = second.start_line == second.end_line
    if single_first != single_second:
        return False
    if single_first:
        return first.start_line == second.start_line
    intersection = max(
        0, min(first.end_line, second.end_line) - max(first.start_line, second.start_line) + 1
    )
    union = max(first.end_line, second.end_line) - min(first.start_line, second.start_line) + 1
    # Integer arithmetic keeps the strict 0.6 boundary exact.
    return intersection * 5 > union * 3


def deduplicate(comments: list[ResolvedComment]) -> list[ResolvedComment]:
    kept: list[ResolvedComment] = []
    for comment in sorted(comments, key=lambda item: _SEVERITY[item.severity]):
        if not any(overlaps(comment, existing) for existing in kept):
            kept.append(comment)
    return kept
