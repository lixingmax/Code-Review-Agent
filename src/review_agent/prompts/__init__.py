"""Packaged Markdown prompt resources with allowlist, single-pass rendering, and SHA256 hashes."""

from __future__ import annotations

import hashlib
from functools import cache
from importlib import resources
from string import Template

PROMPT_SPECS: dict[str, frozenset[str]] = {
    "reviewer_system": frozenset(),
    "reviewer_user": frozenset({"other_changed_files", "review_files", "extra_sections"}),
    "reviewer_prior_findings": frozenset({"confirmed_findings"}),
    "critic_system": frozenset(),
    "grouping_system": frozenset(),
    "grouping_user": frozenset({"file_list"}),
    "review_plan_system": frozenset(),
    "compression_system": frozenset(),
    "grace_user": frozenset(),
    "correction_user": frozenset(),
}

PROMPT_NAMES: tuple[str, ...] = tuple(PROMPT_SPECS)


def _normalize(raw: str) -> str:
    return raw.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")


@cache
def _load_template(name: str) -> tuple[str, Template]:
    if name not in PROMPT_SPECS:
        raise ValueError(f"Unknown prompt template: {name!r}")
    resource = resources.files(__name__).joinpath(f"{name}.md")
    if not resource.is_file():
        raise FileNotFoundError(f"Missing prompt resource: {name}.md")
    text = _normalize(resource.read_text(encoding="utf-8"))
    if not text.strip():
        raise ValueError(f"Prompt resource is empty: {name}.md")
    template = Template(text)
    if not template.is_valid():
        raise ValueError(f"Invalid placeholder syntax in prompt resource: {name}.md")
    identifiers = frozenset(template.get_identifiers())
    expected = PROMPT_SPECS[name]
    if identifiers != expected:
        raise ValueError(
            f"Prompt placeholder mismatch in {name}.md: "
            f"expected {sorted(expected)}, got {sorted(identifiers)}"
        )
    return text, template


def load_prompt(name: str) -> str:
    """Return a validated static prompt (must declare no placeholders)."""
    _, template = _load_template(name)
    if PROMPT_SPECS[name]:
        raise ValueError(
            f"Prompt {name!r} requires placeholders {sorted(PROMPT_SPECS[name])}; "
            "use render_prompt() instead"
        )
    return template.substitute()


def render_prompt(name: str, /, **values: str) -> str:
    """Single-pass safe substitution; substituted values are never re-parsed."""
    _, template = _load_template(name)
    expected = PROMPT_SPECS[name]
    provided = frozenset(values)
    missing = sorted(expected - provided)
    extra = sorted(provided - expected)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing={missing}")
        if extra:
            parts.append(f"unexpected={extra}")
        raise ValueError(f"Invalid fields for prompt {name!r}: {', '.join(parts)}")
    for key, value in values.items():
        if not isinstance(value, str):
            raise TypeError(f"Prompt field {key!r} must be str, got {type(value).__name__}")
    return template.substitute(values)


def prompt_hashes() -> dict[str, str]:
    """Return deterministic SHA256 hex digests for every registered prompt resource."""
    result: dict[str, str] = {}
    for name in sorted(PROMPT_SPECS):
        text, _ = _load_template(name)
        result[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return result


def prompt_bundle_sha256() -> str:
    """Return one combined SHA256 fingerprint for the entire prompt set."""
    hashes = prompt_hashes()
    payload = "".join(f"{name}:{digest}\n" for name, digest in hashes.items()).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_all_prompts() -> dict[str, str]:
    """Eagerly load and validate every prompt resource, returning their SHA256 hashes."""
    return prompt_hashes()


def clear_prompt_cache() -> None:
    """Clear the resource cache (intended for offline unit tests)."""
    _load_template.cache_clear()
