"""Deterministic, group-disjoint, label-stratified train/validation/test splitting."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


class SplitError(ValueError):
    """Raised when a leakage-safe split cannot be constructed."""


def _representative_label(values: pd.Series) -> str:
    counts = values.astype(str).value_counts()
    winners = sorted(counts[counts == counts.max()].index.tolist())
    return winners[0]


def _split_group_ids(
    groups: pd.DataFrame,
    holdout_size: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    labels = groups["representative_label"]
    counts = labels.value_counts()
    if (counts < 2).any():
        bad = counts[counts < 2].to_dict()
        raise SplitError(
            "Each class needs at least two independent duplicate groups for stratified splitting; "
            f"insufficient groups: {bad}"
        )
    try:
        left, right = train_test_split(
            groups["group_id"].tolist(),
            test_size=holdout_size,
            random_state=seed,
            shuffle=True,
            stratify=labels.tolist(),
        )
    except ValueError as exc:
        raise SplitError(
            "Could not create a stratified group split. Add independent samples per class or "
            "adjust split proportions. Original error: " + str(exc)
        ) from exc
    return set(map(str, left)), set(map(str, right))


def assert_group_disjoint(frame: pd.DataFrame, group_column: str) -> None:
    """Assert no duplicate group crosses train, validation, and test."""

    grouped = frame.groupby(group_column)["split"].nunique()
    crossing = grouped[grouped > 1]
    if not crossing.empty:
        raise SplitError(f"Duplicate groups cross split boundaries: {crossing.index[:5].tolist()}")


def create_split(
    frame: pd.DataFrame,
    split_config: Mapping[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign rows to train/validation/test while keeping duplicate groups intact."""

    group_column = str(split_config.get("group_column", "exact_duplicate_group"))
    if group_column not in frame.columns:
        raise SplitError(f"Configured group column does not exist: {group_column}")
    train_size = float(split_config["train_size"])
    validation_size = float(split_config["validation_size"])
    test_size = float(split_config["test_size"])
    if abs(train_size + validation_size + test_size - 1.0) > 1e-8:
        raise SplitError("train/validation/test sizes must sum to 1.0")

    group_rows = []
    for group_id, group in frame.groupby(group_column, sort=True):
        group_rows.append(
            {
                "group_id": str(group_id),
                "representative_label": _representative_label(group["category"]),
                "rows": int(len(group)),
                "label_count": int(group["category"].nunique()),
            }
        )
    groups = pd.DataFrame(group_rows)
    train_ids, holdout_ids = _split_group_ids(groups, validation_size + test_size, seed)
    holdout = groups[groups["group_id"].isin(holdout_ids)].reset_index(drop=True)
    relative_test = test_size / (validation_size + test_size)
    validation_ids, test_ids = _split_group_ids(holdout, relative_test, seed + 1)

    result = frame.copy()
    group_values = result[group_column].astype(str)
    result["split"] = ""
    result.loc[group_values.isin(train_ids), "split"] = "train"
    result.loc[group_values.isin(validation_ids), "split"] = "validation"
    result.loc[group_values.isin(test_ids), "split"] = "test"
    if result["split"].eq("").any():
        raise SplitError("Some records were not assigned to a split")
    assert_group_disjoint(result, group_column)

    expected_labels = set(result["category"].astype(str))
    for split_name in ("train", "validation", "test"):
        present = set(result.loc[result["split"] == split_name, "category"].astype(str))
        missing = sorted(expected_labels - present)
        if missing:
            raise SplitError(
                f"Split {split_name!r} is missing labels {missing}; add data or change proportions"
            )

    split_pairs = sorted(zip(result["article_id"].astype(str), result["split"].astype(str), strict=True))
    split_id = hashlib.sha256(
        "\n".join(f"{article_id}\t{split}" for article_id, split in split_pairs).encode("utf-8")
    ).hexdigest()[:16]
    manifest = {
        "split_id": split_id,
        "seed": seed,
        "group_column": group_column,
        "group_disjoint": True,
        "row_counts": result["split"].value_counts().sort_index().to_dict(),
        "group_counts": result.groupby("split")[group_column].nunique().sort_index().to_dict(),
        "class_counts": pd.crosstab(result["split"], result["category"]).to_dict(orient="index"),
        "cross_label_duplicate_groups": int((groups["label_count"] > 1).sum()),
    }
    return result, manifest
