"""Predictive, paired robustness, mitigation, and bootstrap diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


class MetricError(ValueError):
    """Raised when paired arrays are not aligned."""


def _arrays(*values: Sequence[Any]) -> list[np.ndarray]:
    arrays = [np.asarray(value) for value in values]
    lengths = {len(value) for value in arrays}
    if len(lengths) != 1:
        raise MetricError(f"Metric arrays must have identical lengths, got {sorted(lengths)}")
    return arrays


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    zero_division: int = 0,
) -> dict[str, Any]:
    """Compute fixed-label aggregate, per-class, and confusion metrics."""

    truth, predicted = _arrays(y_true, y_pred)
    class_order = [str(label) for label in labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        predicted,
        labels=class_order,
        zero_division=zero_division,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(class_order)
    }
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(truth, predicted, labels=class_order, average="macro", zero_division=zero_division)
        ),
        "balanced_accuracy": float(np.mean(recall)),
        "worst_class_recall": float(np.min(recall)),
        "per_class": per_class,
        "labels": class_order,
        "confusion_matrix": confusion_matrix(truth, predicted, labels=class_order).tolist(),
    }


def paired_robustness_metrics(
    y_true: Sequence[str],
    pred_original: Sequence[str],
    pred_transformed: Sequence[str],
    eligible_mask: Sequence[bool],
    labels: Sequence[str],
    zero_division: int = 0,
) -> dict[str, Any]:
    """Compute PRG and eligible EFR/C2W/W2C/NHR with blueprint denominators."""

    truth, original, transformed, eligible = _arrays(
        y_true, pred_original, pred_transformed, eligible_mask
    )
    eligible = eligible.astype(bool)
    clean = classification_metrics(truth, original, labels, zero_division)
    stress = classification_metrics(truth, transformed, labels, zero_division)
    eligible_n = int(eligible.sum())
    result: dict[str, Any] = {
        "clean": clean,
        "stress": stress,
        "robustness_gap": clean["macro_f1"] - stress["macro_f1"],
        "eligible_n": eligible_n,
        "eligible_fraction": float(eligible.mean()) if len(eligible) else float("nan"),
        "per_class_recall_degradation": {
            label: clean["per_class"][label]["recall"] - stress["per_class"][label]["recall"]
            for label in clean["labels"]
        },
    }
    if eligible_n == 0:
        result.update(
            {
                "eligible_flip_rate": float("nan"),
                "c2w": float("nan"),
                "w2c": float("nan"),
                "net_harm": float("nan"),
                "c2w_conditional": float("nan"),
            }
        )
        return result

    y_e = truth[eligible]
    original_e = original[eligible]
    transformed_e = transformed[eligible]
    correct_original = original_e == y_e
    correct_transformed = transformed_e == y_e
    flip = float(np.mean(original_e != transformed_e))
    c2w = float(np.mean(correct_original & ~correct_transformed))
    w2c = float(np.mean(~correct_original & correct_transformed))
    net_harm = c2w - w2c
    accuracy_gap = float(accuracy_score(y_e, original_e) - accuracy_score(y_e, transformed_e))
    if not np.isclose(net_harm, accuracy_gap):
        raise MetricError("NHR identity failed; paired rows may be misaligned")
    original_correct_n = int(correct_original.sum())
    result.update(
        {
            "eligible_flip_rate": flip,
            "c2w": c2w,
            "w2c": w2c,
            "net_harm": net_harm,
            "c2w_conditional": (
                float(np.sum(correct_original & ~correct_transformed) / original_correct_n)
                if original_correct_n
                else float("nan")
            ),
        }
    )
    return result


def mitigation_comparison(
    original_model: dict[str, Any],
    masked_model: dict[str, Any],
) -> dict[str, float]:
    """Compute clean cost and shortcut-reliance delta from two paired evaluations."""

    return {
        "clean_cost": float(original_model["clean"]["macro_f1"] - masked_model["clean"]["macro_f1"]),
        "shortcut_reliance_delta": float(
            original_model["robustness_gap"] - masked_model["robustness_gap"]
        ),
        "c2w_reduction": float(original_model["c2w"] - masked_model["c2w"]),
    }


def paired_bootstrap(
    y_true: Sequence[str],
    pred_original: Sequence[str],
    pred_transformed: Sequence[str],
    eligible_mask: Sequence[bool],
    labels: Sequence[str],
    replicates: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap paired documents and return percentile intervals for core diagnostics."""

    truth, original, transformed, eligible = _arrays(
        y_true, pred_original, pred_transformed, eligible_mask
    )
    if replicates <= 0:
        return {"replicates": 0, "intervals": {}}
    rng = np.random.default_rng(seed)
    collected: dict[str, list[float]] = {
        "robustness_gap": [],
        "eligible_flip_rate": [],
        "c2w": [],
        "w2c": [],
        "net_harm": [],
    }
    for _ in range(replicates):
        indices = rng.integers(0, len(truth), size=len(truth))
        metrics = paired_robustness_metrics(
            truth[indices],
            original[indices],
            transformed[indices],
            eligible[indices],
            labels,
        )
        for key in collected:
            value = float(metrics[key])
            if np.isfinite(value):
                collected[key].append(value)
    alpha = (1.0 - confidence_level) / 2.0
    intervals: dict[str, Any] = {}
    for key, values in collected.items():
        intervals[key] = (
            {
                "lower": float(np.quantile(values, alpha)),
                "upper": float(np.quantile(values, 1.0 - alpha)),
                "valid_replicates": len(values),
            }
            if values
            else None
        )
    return {"replicates": replicates, "confidence_level": confidence_level, "intervals": intervals}


def paired_bootstrap_mitigation(
    y_true: Sequence[str],
    original_train_clean: Sequence[str],
    original_train_stress: Sequence[str],
    masked_train_clean: Sequence[str],
    masked_train_stress: Sequence[str],
    eligible_mask: Sequence[bool],
    labels: Sequence[str],
    replicates: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap E5 CleanCost, SRD, and C2W reduction on paired documents."""

    truth, a_clean, a_stress, b_clean, b_stress, eligible = _arrays(
        y_true,
        original_train_clean,
        original_train_stress,
        masked_train_clean,
        masked_train_stress,
        eligible_mask,
    )
    if replicates <= 0:
        return {"replicates": 0, "intervals": {}}
    rng = np.random.default_rng(seed)
    collected: dict[str, list[float]] = {
        "clean_cost": [],
        "shortcut_reliance_delta": [],
        "c2w_reduction": [],
    }
    for _ in range(replicates):
        indices = rng.integers(0, len(truth), size=len(truth))
        a_metrics = paired_robustness_metrics(
            truth[indices], a_clean[indices], a_stress[indices], eligible[indices], labels
        )
        b_metrics = paired_robustness_metrics(
            truth[indices], b_clean[indices], b_stress[indices], eligible[indices], labels
        )
        comparison = mitigation_comparison(a_metrics, b_metrics)
        for key, value in comparison.items():
            if np.isfinite(value):
                collected[key].append(float(value))
    alpha = (1.0 - confidence_level) / 2.0
    intervals = {
        key: (
            {
                "lower": float(np.quantile(values, alpha)),
                "upper": float(np.quantile(values, 1.0 - alpha)),
                "valid_replicates": len(values),
            }
            if values
            else None
        )
        for key, values in collected.items()
    }
    return {"replicates": replicates, "confidence_level": confidence_level, "intervals": intervals}
