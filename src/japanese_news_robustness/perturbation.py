"""Reviewed editorial-marker masking for paired robustness experiments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


class MarkerRuleError(ValueError):
    """Raised when marker rules are unsafe or malformed."""


FLAG_MAP = {
    "IGNORECASE": re.IGNORECASE,
    "MULTILINE": re.MULTILINE,
    "DOTALL": re.DOTALL,
}


@dataclass(frozen=True)
class MarkerRule:
    """One human-reviewed regular expression for non-semantic boilerplate."""

    rule_id: str
    pattern: str
    fields: tuple[str, ...]
    flags: int
    rationale: str


def load_marker_rules(
    path: str | Path,
    require_semantic_review: bool = True,
) -> tuple[list[MarkerRule], dict[str, Any]]:
    """Load only enabled, approved, semantically reviewed marker rules."""

    source = Path(path)
    if not source.is_file():
        raise MarkerRuleError(f"Marker rule file does not exist: {source}")
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_rules = payload.get("rules", payload if isinstance(payload, list) else [])
    if not isinstance(raw_rules, list):
        raise MarkerRuleError("marker_rules.json must contain a list under 'rules'")

    approved: list[MarkerRule] = []
    for raw in raw_rules:
        if not isinstance(raw, dict) or not raw.get("enabled", False):
            continue
        if not raw.get("approved", False):
            raise MarkerRuleError(f"Enabled rule is not approved: {raw.get('id', '<missing id>')}")
        if require_semantic_review and raw.get("semantic_review") != "editorial_non_semantic":
            raise MarkerRuleError(
                f"Enabled rule {raw.get('id', '<missing id>')!r} must have "
                "semantic_review='editorial_non_semantic'"
            )
        rule_id = str(raw.get("id", "")).strip()
        pattern = str(raw.get("pattern", ""))
        fields = tuple(raw.get("fields", ["body"]))
        if not rule_id or not pattern:
            raise MarkerRuleError("Every enabled rule needs a non-empty id and pattern")
        if not set(fields) <= {"title", "body"}:
            raise MarkerRuleError(f"Rule {rule_id!r} has invalid fields: {fields}")
        flags = 0
        for name in raw.get("flags", []):
            if name not in FLAG_MAP:
                raise MarkerRuleError(f"Rule {rule_id!r} uses unsupported regex flag {name!r}")
            flags |= FLAG_MAP[name]
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            raise MarkerRuleError(f"Invalid regex in rule {rule_id!r}: {exc}") from exc
        approved.append(
            MarkerRule(
                rule_id=rule_id,
                pattern=pattern,
                fields=fields,
                flags=flags,
                rationale=str(raw.get("rationale", "")),
            )
        )
    metadata = {
        "path": str(source),
        "version": payload.get("version") if isinstance(payload, dict) else None,
        "locked": bool(payload.get("locked", False)) if isinstance(payload, dict) else False,
        "placeholder": payload.get("placeholder", "[EDITORIAL_REMOVED]")
        if isinstance(payload, dict)
        else "[EDITORIAL_REMOVED]",
        "approved_rule_ids": [rule.rule_id for rule in approved],
    }
    return approved, metadata


def _mask_text(text: str, rules: list[MarkerRule], field: str, placeholder: str) -> tuple[str, list[str], int]:
    current = str(text)
    matched_rules: list[str] = []
    removed = 0
    for rule in rules:
        if field not in rule.fields:
            continue
        compiled = re.compile(rule.pattern, rule.flags)

        def replacement(match: re.Match[str]) -> str:
            nonlocal removed
            removed += len(match.group(0))
            return placeholder

        current, count = compiled.subn(replacement, current)
        if count:
            matched_rules.append(rule.rule_id)
    return current, matched_rules, removed


def mask_dataset(
    frame: pd.DataFrame,
    rules: list[MarkerRule],
    placeholder: str = "[EDITORIAL_REMOVED]",
) -> pd.DataFrame:
    """Create paired masked fields and audit columns without overwriting originals."""

    result = frame.copy()
    title_masked: list[str] = []
    body_masked: list[str] = []
    marker_types: list[str] = []
    removed_counts: list[int] = []
    eligible: list[bool] = []
    for row in result.itertuples(index=False):
        title, title_rules, title_removed = _mask_text(row.title_norm, rules, "title", placeholder)
        body, body_rules, body_removed = _mask_text(row.body_norm, rules, "body", placeholder)
        applied = sorted(set(title_rules + body_rules))
        title_masked.append(title)
        body_masked.append(body)
        marker_types.append("|".join(applied))
        removed_counts.append(title_removed + body_removed)
        eligible.append(bool(applied))
    result["title_masked"] = title_masked
    result["body_masked"] = body_masked
    result["marker_type"] = marker_types
    result["removed_char_count"] = removed_counts
    result["eligible"] = eligible
    return result

