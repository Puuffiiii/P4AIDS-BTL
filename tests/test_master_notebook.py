from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "livedoor_complete_pipeline_colab.ipynb"
BUILDER_PATH = ROOT / "tools" / "build_complete_pipeline_notebook.py"


def _load_notebook() -> dict:
    with NOTEBOOK_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def test_master_notebook_is_clean_and_python_cells_parse() -> None:
    notebook = _load_notebook()
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) >= 70

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell.get("execution_count") is None
        assert cell.get("outputs") == []
        ast.parse("".join(cell["source"]), filename=f"cell-{index}")


def test_master_notebook_contains_complete_workflow_without_credentials() -> None:
    notebook = _load_notebook()
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])

    expected_sections = [
        "EDA, feature engineering và exploratory modeling",
        "Character n-gram",
        "Supervised feature selection",
        "Ma trận thí nghiệm chính thức E0–E5",
        "Per-class metric, recall degradation và bootstrap CI",
        "Kiểm kê toàn bộ artifact",
    ]
    for section in expected_sections:
        assert section in source

    assert "kagglehub.dataset_download" in source
    assert "KAGGLE_JSON_PATH" not in source
    assert "KAGGLE_API_TOKEN" not in source
    assert source.count("official_summary = run_experiment(official_config)") == 1


def test_master_notebook_matches_deterministic_builder() -> None:
    spec = importlib.util.spec_from_file_location("master_notebook_builder", BUILDER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    committed = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert module.serialize_notebook() == committed
    assert module.serialize_notebook() == module.serialize_notebook()
