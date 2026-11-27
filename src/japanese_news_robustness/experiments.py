"""Reproducible E0-E5 experiment orchestration and artifact generation."""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from .audit import audit_dataset
from .config import Config, dump_config
from .data import load_dataset
from .duplicates import assign_near_duplicate_groups
from .metrics import (
    classification_metrics,
    mitigation_comparison,
    paired_bootstrap,
    paired_bootstrap_mitigation,
    paired_robustness_metrics,
)
from .modeling import (
    ModelingError,
    build_estimator,
    compose_text,
    fit_estimator,
    predict_timed,
    top_linear_features,
)
from .perturbation import MarkerRuleError, load_marker_rules, mask_dataset
from .plotting import plot_class_distribution, plot_confusion
from .preprocessing import prepare_dataset
from .splitting import create_split
from .utils import build_logger, now_utc, seed_everything, write_json


RESULT_COLUMNS = [
    "run_id",
    "dataset_hash",
    "split_id",
    "seed",
    "experiment_id",
    "status",
    "evaluation_split",
    "input_fields",
    "text_normalization",
    "tokenizer_name",
    "tokenizer_mode",
    "vectorizer",
    "ngram_range",
    "min_df",
    "max_df",
    "classifier",
    "classifier_params",
    "train_n",
    "val_n",
    "test_n",
    "eligible_n",
    "macro_f1_clean",
    "macro_f1_stress",
    "robustness_gap",
    "eligible_flip_rate",
    "c2w",
    "w2c",
    "net_harm",
    "worst_class_recall_clean",
    "worst_class_recall_stress",
    "fit_seconds",
    "inference_seconds",
    "notes",
]


def _base_row(
    config: Config,
    dataset_hash: str,
    split_manifest: Mapping[str, Any],
    seed: int,
    experiment_id: str,
    fields: Sequence[str],
) -> dict[str, Any]:
    vectorizer = config.model.vectorizer
    counts = split_manifest["row_counts"]
    return {
        "run_id": f"{config.name}_seed{seed}",
        "dataset_hash": dataset_hash,
        "split_id": split_manifest["split_id"],
        "seed": seed,
        "experiment_id": experiment_id,
        "status": "completed",
        "evaluation_split": "test",
        "input_fields": "+".join(fields),
        "text_normalization": str(config.data.normalization.unicode_form),
        "tokenizer_name": "character",
        "tokenizer_mode": "",
        "vectorizer": "tfidf",
        "ngram_range": str(list(vectorizer.ngram_range)),
        "min_df": vectorizer.min_df,
        "max_df": vectorizer.max_df,
        "classifier": str(config.model.classifier),
        "classifier_params": f"C={config.model.linear_svc.C}",
        "train_n": int(counts["train"]),
        "val_n": int(counts["validation"]),
        "test_n": int(counts["test"]),
        "eligible_n": np.nan,
        "macro_f1_clean": np.nan,
        "macro_f1_stress": np.nan,
        "robustness_gap": np.nan,
        "eligible_flip_rate": np.nan,
        "c2w": np.nan,
        "w2c": np.nan,
        "net_harm": np.nan,
        "worst_class_recall_clean": np.nan,
        "worst_class_recall_stress": np.nan,
        "fit_seconds": np.nan,
        "inference_seconds": np.nan,
        "notes": "",
    }


def _fill_classification(row: dict[str, Any], metrics: Mapping[str, Any]) -> None:
    row["macro_f1_clean"] = metrics["macro_f1"]
    row["worst_class_recall_clean"] = metrics["worst_class_recall"]


def _fill_robustness(row: dict[str, Any], metrics: Mapping[str, Any]) -> None:
    row["eligible_n"] = metrics["eligible_n"]
    row["macro_f1_clean"] = metrics["clean"]["macro_f1"]
    row["macro_f1_stress"] = metrics["stress"]["macro_f1"]
    row["robustness_gap"] = metrics["robustness_gap"]
    row["eligible_flip_rate"] = metrics["eligible_flip_rate"]
    row["c2w"] = metrics["c2w"]
    row["w2c"] = metrics["w2c"]
    row["net_harm"] = metrics["net_harm"]
    row["worst_class_recall_clean"] = metrics["clean"]["worst_class_recall"]
    row["worst_class_recall_stress"] = metrics["stress"]["worst_class_recall"]


def _prediction_frame(
    subset: pd.DataFrame,
    clean: Sequence[str],
    stress: Sequence[str],
    model_name: str,
) -> pd.DataFrame:
    """Create a license-safe paired prediction table with no article text."""

    result = subset[
        ["article_id", "split", "category", "eligible", "marker_type", "removed_char_count"]
    ].copy()
    result = result.rename(columns={"category": "true_label"})
    result["model"] = model_name
    result["pred_clean"] = np.asarray(clean, dtype=str)
    result["pred_stress"] = np.asarray(stress, dtype=str)
    result["is_correct_clean"] = result["pred_clean"] == result["true_label"]
    result["is_correct_stress"] = result["pred_stress"] == result["true_label"]
    return result


def _save_model(estimator: Any, path: Path, enabled: bool) -> None:
    if enabled:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(estimator, path)


def _evaluate_single(
    estimator: Any,
    subset: pd.DataFrame,
    fields: Sequence[str],
    separator: str,
    labels: Sequence[str],
    masked: bool = False,
) -> tuple[np.ndarray, dict[str, Any], float]:
    text = compose_text(subset, fields, separator, masked=masked)
    predictions, seconds = predict_timed(estimator, text)
    metrics = classification_metrics(subset["category"].astype(str), predictions, labels)
    return predictions, metrics, seconds


def _write_summary_markdown(results: pd.DataFrame, path: Path, notes: list[str]) -> None:
    columns = [
        "seed",
        "experiment_id",
        "status",
        "evaluation_split",
        "macro_f1_clean",
        "macro_f1_stress",
        "robustness_gap",
        "eligible_n",
    ]
    shown = results[columns].copy()
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for values in shown.itertuples(index=False, name=None):
        cells = []
        for value in values:
            if pd.isna(value):
                cells.append("NA")
            elif isinstance(value, float):
                cells.append(f"{value:.6f}")
            else:
                cells.append(str(value).replace("|", "\\|"))
        body.append("| " + " | ".join(cells) + " |")
    table = "\n".join([header, divider, *body])
    content = [
        "# Experiment summary",
        "",
        "Values are generated from the configured dataset. Missing stress metrics are not coerced to zero.",
        "",
        table,
    ]
    if notes:
        content.extend(["", "## Notes", "", *[f"- {note}" for note in notes]])
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def _run_seed(
    config: Config,
    prepared: pd.DataFrame,
    manifest: Mapping[str, Any],
    audit_summary: Mapping[str, Any],
    seed: int,
    root: Path,
    rules: list[Any],
    rule_metadata: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    seed_everything(seed)
    seed_dir = root / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger(f"jnr.seed{seed}", seed_dir / "run.log")
    logger.info("Creating leakage-safe split for seed %d", seed)
    split_frame, split_manifest = create_split(prepared, config.data.split, seed)
    transformed = mask_dataset(split_frame, rules, str(config.markers.placeholder))
    dump_config(config, seed_dir / "config.yaml")
    write_json(split_manifest, seed_dir / "split_manifest.json")
    split_frame[["article_id", "category", "exact_duplicate_group", "split"]].to_csv(
        seed_dir / "split_manifest.csv", index=False
    )

    enabled = set(config.experiments.enabled)
    if (enabled & {"e4", "e5"}) and rules and not rule_metadata.get("locked", False):
        raise MarkerRuleError(
            "E4/E5 require marker_rules.json to have locked=true before final test evaluation"
        )

    train = transformed[transformed["split"] == "train"].reset_index(drop=True)
    validation = transformed[transformed["split"] == "validation"].reset_index(drop=True)
    test = transformed[transformed["split"] == "test"].reset_index(drop=True)
    labels = sorted(transformed["category"].astype(str).unique().tolist())
    fields = list(config.model.input_fields)
    separator = str(config.model.separator)
    save_models = bool(config.output.save_models)
    rows: list[dict[str, Any]] = []
    evaluation_payloads: dict[str, Any] = {}
    notes: list[str] = []

    # E0: majority-class sanity check.
    if "e0" in enabled:
        logger.info("E0: fitting majority-class baseline")
        estimator = build_estimator(config.model, seed, kind="dummy")
        fitted = fit_estimator(
            estimator,
            compose_text(train, fields, separator),
            train["category"].astype(str),
        )
        predictions, metrics, inference = _evaluate_single(
            fitted.estimator, test, fields, separator, labels
        )
        row = _base_row(config, manifest["sha256"], split_manifest, seed, "e0_dummy", fields)
        row.update(
            {
                "classifier": "dummy_most_frequent",
                "vectorizer": "not_applicable",
                "ngram_range": "",
                "fit_seconds": fitted.fit_seconds,
                "inference_seconds": inference,
            }
        )
        _fill_classification(row, metrics)
        rows.append(row)
        evaluation_payloads["e0_dummy"] = metrics

    # E1: fixed, interpretable char TF-IDF + LinearSVC baseline.
    e1_model: Any = None
    e1_clean: np.ndarray | None = None
    e1_stress: np.ndarray | None = None
    e1_pair: dict[str, Any] | None = None
    if enabled & {"e1", "e4", "e5"}:
        logger.info("E1: fitting char TF-IDF + LinearSVC")
        estimator = build_estimator(config.model, seed)
        fitted = fit_estimator(
            estimator,
            compose_text(train, fields, separator),
            train["category"].astype(str),
        )
        e1_model = fitted.estimator
        e1_clean, clean_metrics, clean_seconds = _evaluate_single(
            e1_model, test, fields, separator, labels, masked=False
        )
        e1_stress, _, stress_seconds = _evaluate_single(
            e1_model, test, fields, separator, labels, masked=True
        )
        e1_pair = paired_robustness_metrics(
            test["category"].astype(str),
            e1_clean,
            e1_stress,
            test["eligible"].astype(bool),
            labels,
        )
        row = _base_row(config, manifest["sha256"], split_manifest, seed, "e1_char_svm", fields)
        row.update(
            {
                "fit_seconds": fitted.fit_seconds,
                "inference_seconds": clean_seconds,
            }
        )
        _fill_classification(row, clean_metrics)
        rows.append(row)
        evaluation_payloads["e1_char_svm"] = clean_metrics
        _save_model(e1_model, seed_dir / "models" / "e1_char_svm.joblib", save_models)
        features = top_linear_features(e1_model, int(config.experiments.top_features_per_class))
        features.to_csv(seed_dir / "top_features_e1.csv", index=False)
        _prediction_frame(test, e1_clean, e1_stress, "e1_original_train").to_csv(
            seed_dir / "predictions_e1.csv", index=False
        )
        if bool(config.output.save_figures):
            plot_confusion(clean_metrics, seed_dir / "figures" / "e1_confusion.png", "E1 clean test")

    # E2: field ablations are selected using validation only.
    if "e2" in enabled:
        for ablation_fields in config.experiments.field_ablation:
            selected = list(ablation_fields)
            experiment_id = "e2_" + "_".join(selected)
            logger.info("E2: %s", "+".join(selected))
            estimator = build_estimator(config.model, seed)
            fitted = fit_estimator(
                estimator,
                compose_text(train, selected, separator),
                train["category"].astype(str),
            )
            _, metrics, inference = _evaluate_single(
                fitted.estimator, validation, selected, separator, labels
            )
            row = _base_row(config, manifest["sha256"], split_manifest, seed, experiment_id, selected)
            row.update(
                {
                    "evaluation_split": "validation",
                    "fit_seconds": fitted.fit_seconds,
                    "inference_seconds": inference,
                    "notes": "Model selection result; final test was not used for this ablation.",
                }
            )
            _fill_classification(row, metrics)
            rows.append(row)
            evaluation_payloads[experiment_id] = metrics

    # E3: representation ablation on validation. Missing optional Sudachi is explicit.
    if "e3" in enabled:
        for representation in config.experiments.representations:
            override = representation.to_dict() if isinstance(representation, Config) else dict(representation)
            experiment_id = "e3_" + str(override["name"])
            logger.info("E3: %s", override["name"])
            row = _base_row(config, manifest["sha256"], split_manifest, seed, experiment_id, fields)
            row["evaluation_split"] = "validation"
            row["tokenizer_name"] = str(override.get("representation", "char"))
            row["tokenizer_mode"] = str(override.get("mode", ""))
            row["ngram_range"] = str(override.get("ngram_range", [1, 2]))
            try:
                estimator = build_estimator(config.model, seed, representation_override=override)
                fitted = fit_estimator(
                    estimator,
                    compose_text(train, fields, separator),
                    train["category"].astype(str),
                )
                _, metrics, inference = _evaluate_single(
                    fitted.estimator, validation, fields, separator, labels
                )
                row.update(
                    {
                        "fit_seconds": fitted.fit_seconds,
                        "inference_seconds": inference,
                        "notes": "Representation comparison evaluated on validation only.",
                    }
                )
                _fill_classification(row, metrics)
                top_linear_features(
                    fitted.estimator, int(config.experiments.top_features_per_class)
                ).to_csv(seed_dir / f"top_features_{experiment_id}.csv", index=False)
                evaluation_payloads[experiment_id] = metrics
            except ModelingError as exc:
                row.update({"status": "skipped", "notes": str(exc)})
                notes.append(f"{experiment_id} skipped: {exc}")
            rows.append(row)

    # E4: the frozen E1 model is evaluated on paired, actually transformed documents.
    if "e4" in enabled:
        row = _base_row(config, manifest["sha256"], split_manifest, seed, "e4_marker_stress", fields)
        if not rules or int(test["eligible"].sum()) == 0:
            row.update(
                {
                    "status": "skipped",
                    "notes": "No locked, approved marker produced eligible test documents; stress metrics are undefined.",
                    "eligible_n": int(test["eligible"].sum()),
                }
            )
            notes.append("E4 skipped because no semantically approved marker was eligible on test.")
        else:
            assert e1_pair is not None and e1_clean is not None and e1_stress is not None
            _fill_robustness(row, e1_pair)
            bootstrap = paired_bootstrap(
                test["category"].astype(str),
                e1_clean,
                e1_stress,
                test["eligible"].astype(bool),
                labels,
                replicates=int(config.eval.bootstrap_replicates),
                confidence_level=float(config.eval.confidence_level),
                seed=seed,
            )
            evaluation_payloads["e4_marker_stress"] = {**e1_pair, "bootstrap": bootstrap}
            write_json(bootstrap, seed_dir / "e4_bootstrap.json")
        rows.append(row)

    # E5: same model/config, train text condition is the only intended change.
    if "e5" in enabled:
        row = _base_row(config, manifest["sha256"], split_manifest, seed, "e5_masked_train", fields)
        if not rules or int(train["eligible"].sum()) == 0 or int(test["eligible"].sum()) == 0:
            row.update(
                {
                    "status": "skipped",
                    "eligible_n": int(test["eligible"].sum()),
                    "notes": "E5 requires approved marker-bearing documents in both train and test.",
                }
            )
            notes.append("E5 skipped because eligible train/test support was unavailable.")
        else:
            logger.info("E5: fitting mitigation model on masked training text")
            estimator = build_estimator(config.model, seed)
            fitted = fit_estimator(
                estimator,
                compose_text(train, fields, separator, masked=True),
                train["category"].astype(str),
            )
            masked_model = fitted.estimator
            clean_predictions, _, clean_seconds = _evaluate_single(
                masked_model, test, fields, separator, labels, masked=False
            )
            stress_predictions, _, stress_seconds = _evaluate_single(
                masked_model, test, fields, separator, labels, masked=True
            )
            paired = paired_robustness_metrics(
                test["category"].astype(str),
                clean_predictions,
                stress_predictions,
                test["eligible"].astype(bool),
                labels,
            )
            _fill_robustness(row, paired)
            row.update(
                {
                    "fit_seconds": fitted.fit_seconds,
                    "inference_seconds": clean_seconds + stress_seconds,
                }
            )
            comparison = mitigation_comparison(e1_pair, paired) if e1_pair is not None else {}
            mitigation_bootstrap = (
                paired_bootstrap_mitigation(
                    test["category"].astype(str),
                    e1_clean,
                    e1_stress,
                    clean_predictions,
                    stress_predictions,
                    test["eligible"].astype(bool),
                    labels,
                    replicates=int(config.eval.bootstrap_replicates),
                    confidence_level=float(config.eval.confidence_level),
                    seed=seed,
                )
                if e1_clean is not None and e1_stress is not None
                else {"replicates": 0, "intervals": {}}
            )
            row["notes"] = "; ".join(f"{key}={value:.6f}" for key, value in comparison.items())
            evaluation_payloads["e5_masked_train"] = {
                **paired,
                "comparison_to_original_train": comparison,
                "comparison_bootstrap": mitigation_bootstrap,
            }
            write_json(mitigation_bootstrap, seed_dir / "e5_comparison_bootstrap.json")
            _save_model(masked_model, seed_dir / "models" / "e5_masked_train.joblib", save_models)
            _prediction_frame(
                test, clean_predictions, stress_predictions, "e5_masked_train"
            ).to_csv(seed_dir / "predictions_e5.csv", index=False)
        rows.append(row)

    results = pd.DataFrame(rows).reindex(columns=RESULT_COLUMNS)
    results.to_csv(seed_dir / "experiment_results.csv", index=False)
    write_json(evaluation_payloads, seed_dir / "evaluation.json")
    write_json(
        {
            "started_or_completed_utc": now_utc(),
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "dataset_rows": int(len(prepared)),
            "dataset_hash": manifest["sha256"],
            "audit": audit_summary,
        },
        seed_dir / "environment.json",
    )
    _write_summary_markdown(results, seed_dir / "summary.md", notes)
    logger.info("Seed %d completed; artifacts: %s", seed, seed_dir)
    return results, {"seed": seed, "split": split_manifest, "notes": notes}


def _aggregate_results(results: pd.DataFrame) -> dict[str, Any]:
    numeric = [
        "macro_f1_clean",
        "macro_f1_stress",
        "robustness_gap",
        "eligible_flip_rate",
        "c2w",
        "w2c",
        "net_harm",
        "worst_class_recall_clean",
        "worst_class_recall_stress",
        "fit_seconds",
        "inference_seconds",
    ]
    completed = results[results["status"] == "completed"]
    summary: dict[str, Any] = {}
    for experiment_id, group in completed.groupby("experiment_id", sort=True):
        metrics: dict[str, Any] = {"runs": int(len(group))}
        for column in numeric:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            metrics[column] = (
                {
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                }
                if len(values)
                else None
            )
        summary[str(experiment_id)] = metrics
    return summary


def run_experiment(config: Config) -> dict[str, Any]:
    """Run configured E0-E5 experiments and return output paths and summaries."""

    started = time.perf_counter()
    output_root = Path(str(config.output.root)).expanduser().resolve() / str(config.name)
    output_root.mkdir(parents=True, exist_ok=True)
    root_logger = build_logger("jnr", output_root / "run.log")
    root_logger.info("Loading dataset from %s", config.data.path)
    raw, manifest = load_dataset(config.data)
    prepared = prepare_dataset(raw, config.data.normalization)
    prepared, near_duplicate_manifest = assign_near_duplicate_groups(
        prepared, config.data.get("near_duplicates", {})
    )
    audit_summary, quality_table, distribution = audit_dataset(prepared)
    audit_summary["near_duplicate_detection"] = near_duplicate_manifest
    write_json(manifest, output_root / "dataset_manifest.json")
    write_json(audit_summary, output_root / "dataset_audit.json")
    quality_table.to_csv(output_root / "data_quality_summary.csv", index=False)
    distribution.to_csv(output_root / "class_distribution.csv", index=False)
    dump_config(config, output_root / "config.yaml")
    if bool(config.output.save_figures):
        plot_class_distribution(distribution, output_root / "figures" / "class_distribution.png")

    rules, rule_metadata = load_marker_rules(
        config.markers.rules_path,
        require_semantic_review=bool(config.markers.require_semantic_review),
    )
    write_json(rule_metadata, output_root / "marker_rule_manifest.json")
    all_results: list[pd.DataFrame] = []
    seed_summaries: list[dict[str, Any]] = []
    for seed in config.train.seeds:
        results, seed_summary = _run_seed(
            config,
            prepared,
            manifest,
            audit_summary,
            int(seed),
            output_root,
            rules,
            rule_metadata,
        )
        all_results.append(results)
        seed_summaries.append(seed_summary)

    combined = pd.concat(all_results, ignore_index=True).reindex(columns=RESULT_COLUMNS)
    combined.to_csv(output_root / "experiment_results.csv", index=False)
    aggregate = _aggregate_results(combined)
    summary = {
        "experiment_name": str(config.name),
        "dataset_hash": manifest["sha256"],
        "dataset_rows": int(len(prepared)),
        "number_of_classes": int(prepared["category"].nunique()),
        "elapsed_seconds": time.perf_counter() - started,
        "seeds": seed_summaries,
        "aggregate": aggregate,
        "output_directory": str(output_root),
    }
    write_json(summary, output_root / "summary.json")
    _write_summary_markdown(
        combined,
        output_root / "summary.md",
        [note for seed_summary in seed_summaries for note in seed_summary["notes"]],
    )
    root_logger.info("All configured runs completed in %.2f seconds", summary["elapsed_seconds"])
    return summary
