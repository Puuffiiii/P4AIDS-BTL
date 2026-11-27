"""Static figures generated only from observed dataset or experiment outputs."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

_cache = Path(tempfile.gettempdir()) / "jnr-matplotlib-cache"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_class_distribution(distribution: pd.DataFrame, path: str | Path) -> Path:
    """Save a category count bar chart."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    ordered = distribution.sort_values("count", ascending=False)
    axis.bar(ordered["category"].astype(str), ordered["count"].astype(int))
    axis.set_title("Observed category distribution")
    axis.set_ylabel("Documents")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def plot_confusion(metrics: dict[str, Any], path: str | Path, title: str) -> Path:
    """Save a row-normalized confusion matrix from a metric payload."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
    labels = metrics["labels"]
    size = max(6, len(labels) * 0.8)
    figure, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set_xlabel("Predicted category")
    axis.set_ylabel("Published category")
    axis.set_title(title)
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(column, row, f"{normalized[row, column]:.2f}", ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination
