from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from japanese_news_robustness.metrics import paired_robustness_metrics
from japanese_news_robustness.perturbation import MarkerRuleError, load_marker_rules, mask_dataset


def test_enabled_rule_requires_semantic_approval(tmp_path: Path) -> None:
    path = tmp_path / "rules.json"
    path.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "id": "unsafe",
                        "pattern": "重要",
                        "fields": ["body"],
                        "enabled": True,
                        "approved": True,
                        "semantic_review": "uncertain",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(MarkerRuleError, match="editorial_non_semantic"):
        load_marker_rules(path)


def test_masking_preserves_original_and_tracks_eligibility(tiny_project: dict[str, Path]) -> None:
    rules, metadata = load_marker_rules(tiny_project["rules"])
    frame = pd.DataFrame(
        {"title_norm": ["題名"], "body_norm": ["本文。編集部署名：テスト媒体。末尾。"]}
    )
    masked = mask_dataset(frame, rules, metadata["placeholder"])
    assert masked.loc[0, "body_norm"] == "本文。編集部署名：テスト媒体。末尾。"
    assert "編集部署名" not in masked.loc[0, "body_masked"]
    assert bool(masked.loc[0, "eligible"])
    assert masked.loc[0, "removed_char_count"] > 0


def test_paired_metric_denominators_and_identity() -> None:
    y = np.array(["a", "a", "b", "b", "b"])
    original = np.array(["a", "a", "b", "a", "b"])
    stress = np.array(["b", "a", "b", "b", "a"])
    eligible = np.array([True, False, False, True, True])
    result = paired_robustness_metrics(y, original, stress, eligible, ["a", "b"])
    assert result["eligible_n"] == 3
    assert result["eligible_flip_rate"] == pytest.approx(1.0)
    assert result["c2w"] == pytest.approx(2 / 3)
    assert result["w2c"] == pytest.approx(1 / 3)
    assert result["net_harm"] == pytest.approx(1 / 3)


def test_empty_eligible_metrics_are_undefined() -> None:
    result = paired_robustness_metrics(
        ["a", "b"], ["a", "b"], ["a", "b"], [False, False], ["a", "b"]
    )
    assert result["eligible_n"] == 0
    assert np.isnan(result["eligible_flip_rate"])

