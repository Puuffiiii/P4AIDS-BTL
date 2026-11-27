"""Dataset contract checks and machine-readable quality summaries."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import pandas as pd


HTML_RE = re.compile(r"<[^>]{1,200}>")
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


class AuditError(ValueError):
    """Raised when data invariants required for modeling are violated."""


def validate_dataset(frame: pd.DataFrame, require_multiple_classes: bool = True) -> None:
    """Assert canonical fields, stable IDs, labels, and at least one text field."""

    required = {"article_id", "category", "title_raw", "body_raw", "title_norm", "body_norm"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise AuditError(f"Dataset is missing canonical columns: {missing}")
    if frame.empty:
        raise AuditError("Dataset contains no records")
    if frame["article_id"].isna().any() or frame["article_id"].astype(str).str.strip().eq("").any():
        raise AuditError("Every record must have a non-empty article_id")
    if frame["article_id"].duplicated().any():
        examples = frame.loc[frame["article_id"].duplicated(False), "article_id"].head().tolist()
        raise AuditError(f"article_id must be unique; duplicate examples: {examples}")
    if frame["category"].isna().any() or frame["category"].astype(str).str.strip().eq("").any():
        raise AuditError("Every record must have a non-empty category label")
    if (frame["title_norm"].str.strip().eq("") & frame["body_norm"].str.strip().eq("")).any():
        bad = frame.loc[
            frame["title_norm"].str.strip().eq("") & frame["body_norm"].str.strip().eq(""),
            "article_id",
        ].head().tolist()
        raise AuditError(f"Records with no usable title or body text: {bad}")
    if require_multiple_classes and frame["category"].nunique() < 2:
        raise AuditError("Classification requires at least two category labels")


def _issue_row(name: str, mask: pd.Series, rule: str, decision: str) -> dict[str, Any]:
    count = int(mask.sum())
    total = int(len(mask))
    return {
        "check": name,
        "n": count,
        "percent": (100.0 * count / total if total else 0.0),
        "detection_rule": rule,
        "default_decision": decision,
    }


def audit_dataset(frame: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute quality checks, class distribution, and descriptive audit metadata."""

    validate_dataset(frame)
    normalized_pair = frame["title_norm"] + "\n" + frame["body_norm"]
    exact_duplicate_mask = normalized_pair.duplicated(keep=False)
    issue_rows = [
        _issue_row(
            "missing_title",
            frame["title_raw"].astype(str).str.strip().eq(""),
            "empty after strip",
            "retain if body is usable; report for title-only ablation",
        ),
        _issue_row(
            "missing_body",
            frame["body_raw"].astype(str).str.strip().eq(""),
            "empty after strip",
            "retain if title is usable; report for body-only ablation",
        ),
        _issue_row(
            "exact_duplicate_record",
            exact_duplicate_mask,
            "same normalized title+body",
            "keep in one duplicate group; never split the group",
        ),
        _issue_row(
            "html_candidate",
            normalized_pair.str.contains(HTML_RE, na=False),
            "HTML-like tag regex",
            "inspect samples before changing visible text",
        ),
        _issue_row(
            "url_in_text",
            normalized_pair.str.contains(URL_RE, na=False),
            "URL regex in title/body",
            "audit as possible content or boilerplate; do not auto-delete",
        ),
        _issue_row(
            "encoding_replacement_character",
            normalized_pair.str.contains("�", regex=False, na=False),
            "Unicode replacement character present",
            "trace source encoding before modeling",
        ),
    ]
    issues = pd.DataFrame(issue_rows)

    distribution = (
        frame.groupby("category", sort=True)
        .agg(
            count=("article_id", "size"),
            median_title_chars=("title_char_count", "median"),
            median_body_chars=("body_char_count", "median"),
            duplicate_groups=("exact_duplicate_group", "nunique"),
        )
        .reset_index()
    )
    distribution["percent"] = 100.0 * distribution["count"] / len(frame)
    priors = distribution.set_index("category")["count"] / len(frame)
    entropy = float(-(priors * priors.map(lambda value: __import__("math").log(value))).sum())
    summary = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "number_of_classes": int(frame["category"].nunique()),
        "labels": sorted(frame["category"].astype(str).unique().tolist()),
        "class_entropy_nats": entropy,
        "minimum_class_support": int(distribution["count"].min()),
        "exact_duplicate_records": int(exact_duplicate_mask.sum()),
        "exact_duplicate_groups": int(frame.loc[exact_duplicate_mask, "exact_duplicate_group"].nunique()),
        "near_duplicate_groups": int(
            (frame.groupby("near_duplicate_group").size() > 1).sum()
        )
        if "near_duplicate_group" in frame.columns
        else None,
        "quality_checks": issue_rows,
    }
    return summary, issues, distribution


def assert_no_forbidden_features(fields: Sequence[str]) -> None:
    """Prevent target or metadata leakage into text composition."""

    allowed = {"title", "body"}
    forbidden = sorted(set(fields) - allowed)
    if forbidden:
        raise AuditError(
            f"Only title/body may be model inputs; forbidden or unknown fields: {forbidden}"
        )
