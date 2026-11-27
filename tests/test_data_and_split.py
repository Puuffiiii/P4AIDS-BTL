from __future__ import annotations

from pathlib import Path

from japanese_news_robustness.data import load_dataset
from japanese_news_robustness.duplicates import assign_near_duplicate_groups
from japanese_news_robustness.preprocessing import prepare_dataset
from japanese_news_robustness.splitting import create_split


def test_original_ldcc_text_layout_is_parsed(tmp_path: Path) -> None:
    for label in ("sports-watch", "movie-enter"):
        category = tmp_path / label
        category.mkdir()
        (category / "article.txt").write_text(
            f"https://example.invalid/{label}\n2012-01-01\n見出し\n\n本文です。\n二行目。\n",
            encoding="utf-8",
        )
    frame, manifest = load_dataset({"path": str(tmp_path), "format": "auto", "encoding": "utf-8"})
    assert len(frame) == 2
    assert set(frame["category"]) == {"sports-watch", "movie-enter"}
    assert frame["body_raw"].str.startswith("本文です").all()
    assert manifest["source_format"] == "ldcc_text"


def test_group_split_is_disjoint_and_stratified(tiny_project: dict[str, Path]) -> None:
    frame, _ = load_dataset({"path": str(tiny_project["data"]), "format": "auto"})
    prepared = prepare_dataset(frame)
    split, manifest = create_split(
        prepared,
        {
            "train_size": 0.70,
            "validation_size": 0.15,
            "test_size": 0.15,
            "group_column": "exact_duplicate_group",
        },
        seed=17,
    )
    assert set(split["split"]) == {"train", "validation", "test"}
    assert manifest["group_disjoint"] is True
    assert split.groupby("exact_duplicate_group")["split"].nunique().max() == 1
    assert all(split.groupby("split")["category"].nunique() == 3)


def test_optional_near_duplicate_detection_is_label_agnostic(tiny_project: dict[str, Path]) -> None:
    frame, _ = load_dataset({"path": str(tiny_project["data"]), "format": "auto"})
    prepared = prepare_dataset(frame)
    grouped, manifest = assign_near_duplicate_groups(
        prepared,
        {
            "enabled": True,
            "char_ngram": 3,
            "cosine_threshold": 0.99,
            "min_df": 1,
            "max_features": 10000,
        },
    )
    assert "near_duplicate_group" in grouped.columns
    assert manifest["enabled"] is True
    assert manifest["method"] == "char_tfidf_cosine_connected_components"
