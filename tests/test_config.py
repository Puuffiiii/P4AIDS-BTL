from __future__ import annotations

from pathlib import Path

import pytest

from japanese_news_robustness.config import ConfigError, load_config


def test_recursive_inheritance_and_dotted_override(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        """
name: base
data:
  path: data/raw
  split: {train_size: 0.7, validation_size: 0.15, test_size: 0.15}
model: {input_fields: [title, body], classifier: linear_svc}
train: {seeds: [1]}
output: {root: outputs}
""",
        encoding="utf-8",
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        """
_base_: base.yaml
name: child
model:
  classifier: dummy
""",
        encoding="utf-8",
    )
    config = load_config(child, ["data.path=/tmp/dataset.csv", "train.seeds=[7, 9]"])
    assert config.name == "child"
    assert config.model.input_fields == ["title", "body"]
    assert config.model.classifier == "dummy"
    assert config.data.path == "/tmp/dataset.csv"
    assert config.train.seeds == [7, 9]


def test_circular_inheritance_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("_base_: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("_base_: a.yaml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Circular"):
        load_config(tmp_path / "a.yaml")

