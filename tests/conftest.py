"""Shared real-code fixtures; generated records are test data, never research results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def tiny_project(tmp_path: Path) -> dict[str, Path]:
    """Create a balanced temporary corpus and locked marker rule for integration tests."""

    data_path = tmp_path / "articles.csv"
    labels = {
        "sports-watch": ("野球", "試合と選手の記録"),
        "it-life-hack": ("技術", "コンピューターとソフトウェア"),
        "movie-enter": ("映画", "俳優と作品の公開"),
    }
    with data_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "category", "title", "content", "url"])
        writer.writeheader()
        counter = 0
        for label, (keyword, description) in labels.items():
            for index in range(14):
                counter += 1
                writer.writerow(
                    {
                        "id": f"article-{counter}",
                        "category": label,
                        "title": f"{keyword}ニュース{index}",
                        "content": f"{description}について詳しく報告します。編集部署名：テスト媒体。記事番号{index}。",
                        "url": f"https://example.invalid/{label}/{index}",
                    }
                )

    rules_path = tmp_path / "marker_rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "version": 1,
                "locked": True,
                "placeholder": "[EDITORIAL_REMOVED]",
                "rules": [
                    {
                        "id": "fixture_editorial_signature",
                        "pattern": "編集部署名：テスト媒体。",
                        "fields": ["body"],
                        "flags": [],
                        "enabled": True,
                        "approved": True,
                        "semantic_review": "editorial_non_semantic",
                        "rationale": "Temporary integration-test boilerplate only.",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "integration_fixture",
                "data": {
                    "path": str(data_path),
                    "format": "auto",
                    "encoding": "utf-8",
                    "recursive": True,
                    "columns": {},
                    "split": {
                        "train_size": 0.70,
                        "validation_size": 0.15,
                        "test_size": 0.15,
                        "group_column": "exact_duplicate_group",
                    },
                    "normalization": {"unicode_form": "NFC", "collapse_whitespace": True},
                },
                "model": {
                    "classifier": "linear_svc",
                    "input_fields": ["title", "body"],
                    "separator": "\n[BODY]\n",
                    "representation": "char",
                    "vectorizer": {
                        "ngram_range": [1, 2],
                        "min_df": 1,
                        "max_df": 1.0,
                        "sublinear_tf": True,
                        "max_features": None,
                    },
                    "linear_svc": {"C": 1.0, "class_weight": None, "max_iter": 5000},
                },
                "markers": {
                    "rules_path": str(rules_path),
                    "placeholder": "[EDITORIAL_REMOVED]",
                    "require_semantic_review": True,
                },
                "experiments": {
                    "enabled": ["e0", "e1", "e2", "e4", "e5"],
                    "field_ablation": [["title"], ["body"], ["title", "body"]],
                    "representations": [],
                    "top_features_per_class": 5,
                },
                "train": {"seeds": [17], "deterministic": True},
                "eval": {"primary_metric": "macro_f1", "bootstrap_replicates": 10, "confidence_level": 0.90, "zero_division": 0},
                "output": {"root": str(tmp_path / "outputs"), "save_models": True, "save_figures": True},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {"root": tmp_path, "data": data_path, "rules": rules_path, "config": config_path}
