from __future__ import annotations

from pathlib import Path

import pandas as pd

from japanese_news_robustness.config import load_config
from japanese_news_robustness.experiments import run_experiment


def test_e0_to_e5_pipeline_writes_reproducible_artifacts(tiny_project: dict[str, Path]) -> None:
    config = load_config(tiny_project["config"])
    summary = run_experiment(config)
    output = Path(summary["output_directory"])
    assert (output / "dataset_manifest.json").is_file()
    assert (output / "dataset_audit.json").is_file()
    assert (output / "seed17" / "split_manifest.json").is_file()
    assert (output / "seed17" / "evaluation.json").is_file()
    assert (output / "seed17" / "e4_bootstrap.json").is_file()
    assert (output / "seed17" / "e5_comparison_bootstrap.json").is_file()
    assert (output / "seed17" / "models" / "e1_char_svm.joblib").is_file()
    assert (output / "seed17" / "models" / "e5_masked_train.joblib").is_file()
    assert (output / "figures" / "class_distribution.png").is_file()
    assert (output / "seed17" / "figures" / "e1_confusion.png").is_file()
    assert (output / "summary.json").is_file()

    results = pd.read_csv(output / "experiment_results.csv")
    assert {"e0_dummy", "e1_char_svm", "e4_marker_stress", "e5_masked_train"} <= set(
        results["experiment_id"]
    )
    assert (results.loc[results["experiment_id"] == "e4_marker_stress", "status"] == "completed").all()
    predictions = pd.read_csv(output / "seed17" / "predictions_e1.csv")
    assert "body_raw" not in predictions.columns
    assert "title_raw" not in predictions.columns
    assert predictions["eligible"].all()
