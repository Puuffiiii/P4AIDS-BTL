#!/usr/bin/env python3
"""Recompute the analyses requested in the review appended to the report.

The script deliberately writes only identifiers, metrics, and short audit
fields.  It never exports article bodies or article snippets.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from japanese_news_robustness.config import load_config
from japanese_news_robustness.data import load_dataset
from japanese_news_robustness.duplicates import assign_near_duplicate_groups
from japanese_news_robustness.metrics import classification_metrics, paired_robustness_metrics
from japanese_news_robustness.modeling import compose_text
from japanese_news_robustness.perturbation import load_marker_rules, mask_dataset
from japanese_news_robustness.preprocessing import prepare_dataset
from japanese_news_robustness.splitting import create_split


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "review_response"
SEEDS = (1, 2, 67)
PRACTICAL_MARGIN = 0.005


def _write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _summary(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    return {
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def _supported_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, list[str]]:
    labels = sorted(np.unique(y_true).astype(str).tolist())
    return (
        float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        labels,
    )


def _full_text_length(frame: pd.DataFrame, title_col: str, body_col: str, separator: str) -> pd.Series:
    return frame[title_col].str.len() + len(separator) + frame[body_col].str.len()


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() or "unavailable"


def _load_common() -> tuple[Any, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Any], dict[str, Any]]:
    config = load_config(ROOT / "outputs" / "e4_stress" / "config.yaml")
    raw, manifest = load_dataset(config.data)
    prepared = prepare_dataset(raw, config.data.normalization)
    rules, rule_meta = load_marker_rules(
        ROOT / str(config.markers.rules_path),
        require_semantic_review=True,
    )
    masked = mask_dataset(prepared, rules, str(config.markers.placeholder))
    deleted = mask_dataset(prepared, rules, "")
    assert masked["article_id"].tolist() == deleted["article_id"].tolist()
    return config, prepared, masked, deleted, rules, {**manifest, **rule_meta}


def analyze_e4(
    config: Any,
    prepared: pd.DataFrame,
    masked: pd.DataFrame,
    deleted: pd.DataFrame,
) -> dict[str, Any]:
    labels = sorted(prepared["category"].astype(str).unique().tolist())
    separator = str(config.model.separator)
    per_seed: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    rule_rows: list[dict[str, Any]] = []
    flip_rows: list[dict[str, Any]] = []
    stable_rows: list[dict[str, Any]] = []
    deletion_rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        split = pd.read_csv(ROOT / "outputs" / "e4_stress" / f"seed{seed}" / "split_manifest.csv")
        split_map = split.set_index("article_id")["split"]
        current = masked.copy()
        current["split"] = current["article_id"].map(split_map)
        current = current[current["split"] == "test"].reset_index(drop=True)
        current_deleted = deleted.set_index("article_id").loc[current["article_id"]].reset_index()
        current_deleted["split"] = "test"

        model = joblib.load(
            ROOT / "outputs" / "e4_stress" / f"seed{seed}" / "models" / "e1_char_svm.joblib"
        )
        clean_text = compose_text(current, ["title", "body"], separator, masked=False)
        masked_text = compose_text(current, ["title", "body"], separator, masked=True)
        deleted_text = compose_text(current_deleted, ["title", "body"], separator, masked=True)
        pred_clean = np.asarray(model.predict(clean_text), dtype=str)
        pred_masked = np.asarray(model.predict(masked_text), dtype=str)
        pred_deleted = np.asarray(model.predict(deleted_text), dtype=str)
        score_clean = np.asarray(model.decision_function(clean_text), dtype=float)
        score_masked = np.asarray(model.decision_function(masked_text), dtype=float)
        classes = np.asarray(model.named_steps["classifier"].classes_, dtype=str)
        class_index = {label: index for index, label in enumerate(classes)}

        artifact = pd.read_csv(
            ROOT / "outputs" / "e4_stress" / f"seed{seed}" / "predictions_e1.csv"
        ).set_index("article_id")
        artifact = artifact.loc[current["article_id"]]
        if not np.array_equal(pred_clean, artifact["pred_clean"].astype(str).to_numpy()):
            raise RuntimeError(f"Seed {seed}: clean predictions do not reproduce the saved artifact")
        if not np.array_equal(pred_masked, artifact["pred_stress"].astype(str).to_numpy()):
            raise RuntimeError(f"Seed {seed}: masked predictions do not reproduce the saved artifact")

        truth = current["category"].astype(str).to_numpy()
        eligible = current["eligible"].astype(bool).to_numpy()
        flip = pred_clean != pred_masked
        metrics = paired_robustness_metrics(truth, pred_clean, pred_masked, eligible, labels)
        eligible_clean_f1, supported_labels = _supported_macro_f1(truth[eligible], pred_clean[eligible])
        eligible_masked_f1, _ = _supported_macro_f1(truth[eligible], pred_masked[eligible])
        fixed_clean_f1 = float(
            f1_score(truth[eligible], pred_clean[eligible], labels=labels, average="macro", zero_division=0)
        )
        fixed_masked_f1 = float(
            f1_score(truth[eligible], pred_masked[eligible], labels=labels, average="macro", zero_division=0)
        )
        clean_len = _full_text_length(current, "title_norm", "body_norm", separator)
        masked_len = _full_text_length(current, "title_masked", "body_masked", separator)
        deleted_len = _full_text_length(current_deleted, "title_masked", "body_masked", separator)

        per_seed.append(
            {
                "seed": seed,
                "test_n": int(len(current)),
                "eligible_n": int(eligible.sum()),
                "eligible_fraction": float(eligible.mean()),
                "flip_n": int(flip[eligible].sum()),
                "eligible_flip_rate": float(flip[eligible].mean()),
                "macro_f1_clean_full": metrics["clean"]["macro_f1"],
                "macro_f1_masked_full": metrics["stress"]["macro_f1"],
                "prg_full": metrics["robustness_gap"],
                "macro_f1_clean_eligible_supported_classes": eligible_clean_f1,
                "macro_f1_masked_eligible_supported_classes": eligible_masked_f1,
                "macro_f1_clean_eligible_fixed_9_classes": fixed_clean_f1,
                "macro_f1_masked_eligible_fixed_9_classes": fixed_masked_f1,
                "supported_classes_eligible": "|".join(supported_labels),
                "matched_characters": int(current.loc[eligible, "removed_char_count"].sum()),
                "placeholder_net_length_change": int((masked_len[eligible] - clean_len[eligible]).sum()),
                "deletion_net_length_change": int((deleted_len[eligible] - clean_len[eligible]).sum()),
                "multi_rule_articles": int(current.loc[eligible, "marker_type"].str.contains(r"\|").sum()),
            }
        )

        for label in labels:
            class_mask = eligible & (truth == label)
            support = int(class_mask.sum())
            if support:
                clean_precision, clean_recall, clean_f1, _ = precision_recall_fscore_support(
                    truth[eligible],
                    pred_clean[eligible],
                    labels=[label],
                    zero_division=0,
                )
                stress_precision, stress_recall, stress_f1, _ = precision_recall_fscore_support(
                    truth[eligible],
                    pred_masked[eligible],
                    labels=[label],
                    zero_division=0,
                )
                class_rows.append(
                    {
                        "seed": seed,
                        "class": label,
                        "eligible_support": support,
                        "clean_precision": float(clean_precision[0]),
                        "clean_recall": float(clean_recall[0]),
                        "clean_f1": float(clean_f1[0]),
                        "masked_precision": float(stress_precision[0]),
                        "masked_recall": float(stress_recall[0]),
                        "masked_f1": float(stress_f1[0]),
                        "flip_n": int((class_mask & flip).sum()),
                    }
                )
            else:
                class_rows.append(
                    {
                        "seed": seed,
                        "class": label,
                        "eligible_support": 0,
                        "clean_precision": math.nan,
                        "clean_recall": math.nan,
                        "clean_f1": math.nan,
                        "masked_precision": math.nan,
                        "masked_recall": math.nan,
                        "masked_f1": math.nan,
                        "flip_n": 0,
                    }
                )

        for rule_id in sorted({part for value in current["marker_type"] for part in str(value).split("|") if part}):
            rule_mask = current["marker_type"].str.split("|").map(lambda values: rule_id in values).to_numpy()
            rule_rows.append(
                {
                    "seed": seed,
                    "rule_id": rule_id,
                    "eligible_n": int(rule_mask.sum()),
                    "flip_n": int((rule_mask & flip).sum()),
                    "flip_rate": float(flip[rule_mask].mean()) if rule_mask.any() else math.nan,
                    "overlap_n": int((rule_mask & current["marker_type"].str.contains(r"\|").to_numpy()).sum()),
                    "matched_characters": int(current.loc[rule_mask, "removed_char_count"].sum()),
                }
            )

        for row_index in np.flatnonzero(eligible & flip):
            clean_label = pred_clean[row_index]
            masked_label = pred_masked[row_index]
            a = class_index[clean_label]
            b = class_index[masked_label]
            flip_rows.append(
                {
                    "seed": seed,
                    "article_id": current.loc[row_index, "article_id"],
                    "source_file": current.loc[row_index, "source_file"],
                    "rule_id": current.loc[row_index, "marker_type"],
                    "true_label": truth[row_index],
                    "pred_clean": clean_label,
                    "pred_masked": masked_label,
                    "transition": (
                        "correct_to_wrong"
                        if clean_label == truth[row_index] and masked_label != truth[row_index]
                        else "wrong_to_correct"
                        if clean_label != truth[row_index] and masked_label == truth[row_index]
                        else "wrong_to_different_wrong"
                    ),
                    "score_clean_class_before": score_clean[row_index, a],
                    "score_clean_class_after": score_masked[row_index, a],
                    "score_masked_class_before": score_clean[row_index, b],
                    "score_masked_class_after": score_masked[row_index, b],
                    "delta_score_clean_class": score_masked[row_index, a] - score_clean[row_index, a],
                    "delta_score_masked_class": score_masked[row_index, b] - score_clean[row_index, b],
                    "competing_margin_before": score_clean[row_index, a] - score_clean[row_index, b],
                    "competing_margin_after": score_masked[row_index, a] - score_masked[row_index, b],
                }
            )

        stable_indices = np.flatnonzero(eligible & ~flip)
        movements = np.max(np.abs(score_masked[stable_indices] - score_clean[stable_indices]), axis=1)
        for local_index in np.argsort(movements)[-2:][::-1]:
            row_index = int(stable_indices[local_index])
            predicted = pred_clean[row_index]
            predicted_index = class_index[predicted]
            alternatives = [index for index in range(len(classes)) if index != predicted_index]
            competitor_index = max(
                alternatives,
                key=lambda index: max(score_clean[row_index, index], score_masked[row_index, index]),
            )
            stable_rows.append(
                {
                    "seed": seed,
                    "article_id": current.loc[row_index, "article_id"],
                    "source_file": current.loc[row_index, "source_file"],
                    "rule_id": current.loc[row_index, "marker_type"],
                    "true_label": truth[row_index],
                    "prediction_both": predicted,
                    "competitor": classes[competitor_index],
                    "maximum_absolute_class_score_change": float(movements[local_index]),
                    "margin_before": score_clean[row_index, predicted_index]
                    - score_clean[row_index, competitor_index],
                    "margin_after": score_masked[row_index, predicted_index]
                    - score_masked[row_index, competitor_index],
                }
            )

        deletion_pair = paired_robustness_metrics(truth, pred_clean, pred_deleted, eligible, labels)
        deletion_rows.append(
            {
                "seed": seed,
                "eligible_n": int(eligible.sum()),
                "matched_characters": int(current.loc[eligible, "removed_char_count"].sum()),
                "placeholder_flip_n": int((eligible & (pred_clean != pred_masked)).sum()),
                "deletion_flip_n": int((eligible & (pred_clean != pred_deleted)).sum()),
                "placeholder_macro_f1": metrics["stress"]["macro_f1"],
                "deletion_macro_f1": deletion_pair["stress"]["macro_f1"],
                "placeholder_prg": metrics["robustness_gap"],
                "deletion_prg": deletion_pair["robustness_gap"],
                "placeholder_versus_deletion_prediction_disagreement_n": int(
                    (eligible & (pred_masked != pred_deleted)).sum()
                ),
            }
        )

    per_seed_frame = pd.DataFrame(per_seed)
    per_seed_frame.to_csv(OUT / "e4_recomputed_by_seed.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUT / "e4_eligible_per_class.csv", index=False)
    pd.DataFrame(rule_rows).to_csv(OUT / "e4_per_rule.csv", index=False)
    pd.DataFrame(flip_rows).to_csv(OUT / "e4_flip_cases_with_scores.csv", index=False)
    pd.DataFrame(stable_rows).to_csv(OUT / "e4_large_score_change_stable_cases.csv", index=False)
    pd.DataFrame(deletion_rows).to_csv(OUT / "e4_placeholder_vs_deletion.csv", index=False)

    bootstrap = pd.read_csv(
        ROOT / "outputs" / "report_ready" / "master_summary" / "tables" / "official_bootstrap_intervals.csv"
    )
    gap_ci = bootstrap[(bootstrap["family"] == "e4") & (bootstrap["metric"] == "robustness_gap")]
    equivalence = gap_ci.assign(
        practical_margin=PRACTICAL_MARGIN,
        ci_within_margin=(gap_ci["lower"] >= -PRACTICAL_MARGIN)
        & (gap_ci["upper"] <= PRACTICAL_MARGIN),
    )
    equivalence.to_csv(OUT / "e4_practical_margin_check.csv", index=False)

    summary = {
        "eligible_flip_rate": _summary(per_seed_frame["eligible_flip_rate"]),
        "flip_counts": per_seed_frame[["seed", "flip_n", "eligible_n"]].to_dict(orient="records"),
        "total_seed_test_observations": int(per_seed_frame["eligible_n"].sum()),
        "total_flips": int(per_seed_frame["flip_n"].sum()),
        "practical_margin_macro_f1": PRACTICAL_MARGIN,
        "all_gap_cis_within_practical_margin": bool(equivalence["ci_within_margin"].all()),
    }
    _write_json(summary, OUT / "e4_summary.json")
    return summary


def matcher_boundary_audit(prepared: pd.DataFrame, rules: list[Any], placeholder: str) -> None:
    examples = {
        "related_articles_heading": ("導入文\n■関連記事\n記事A", "導入文の途中に■関連記事という語がある。"),
        "related_links_heading": ("導入文\n■関連リンク\nhttps://example.invalid", "導入文の途中に■関連リンクという語がある。"),
        "article_author_byline": ("本文\n記事執筆：山田太郎\n末尾", "本文では記事執筆：山田太郎が説明した。"),
        "sports_watch_brand_prefix": ("【Sports Watch】試合結果を分析", "速報【Sports Watch】試合結果を分析"),
    }
    rows: list[dict[str, Any]] = []
    for rule in rules:
        compiled = re.compile(rule.pattern, rule.flags)
        positive, negative = examples[rule.rule_id]
        for case, text in (("line_boundary_positive", positive), ("mid_clause_negative", negative)):
            matches = list(compiled.finditer(text))
            rows.append(
                {
                    "rule_id": rule.rule_id,
                    "case": case,
                    "match_count": len(matches),
                    "match_spans": "|".join(f"{match.start()}:{match.end()}" for match in matches),
                    "result": compiled.sub(placeholder, text),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "matcher_boundary_examples.csv", index=False)

    all_masked = mask_dataset(prepared, rules, placeholder)
    counts: list[dict[str, Any]] = []
    for rule in rules:
        matched = all_masked["marker_type"].str.split("|").map(lambda values: rule.rule_id in values)
        counts.append({"rule_id": rule.rule_id, "article_n": int(matched.sum())})
    pd.DataFrame(counts).to_csv(OUT / "matcher_full_corpus_counts.csv", index=False)


def analyze_form_only(config: Any, prepared: pd.DataFrame) -> None:
    combined = prepared["title_norm"].astype(str) + "\n" + prepared["body_norm"].astype(str)
    features = pd.DataFrame(
        {
            "title_char_count": prepared["title_char_count"].astype(float),
            "body_char_count": prepared["body_char_count"].astype(float),
            "line_count": combined.str.count("\n").astype(float) + 1.0,
            "whitespace_ratio": combined.map(
                lambda text: sum(char.isspace() for char in text) / max(1, len(text))
            ),
            **{
                column: prepared[column].astype(float)
                for column in (
                    "kanji_ratio",
                    "hiragana_ratio",
                    "katakana_ratio",
                    "latin_ratio",
                    "digit_ratio",
                    "other_ratio",
                )
            },
        }
    )
    rows: list[dict[str, Any]] = []
    labels = sorted(prepared["category"].astype(str).unique().tolist())
    for seed in SEEDS:
        split = pd.read_csv(ROOT / "outputs" / "e4_stress" / f"seed{seed}" / "split_manifest.csv")
        split_map = split.set_index("article_id")["split"]
        assigned = prepared["article_id"].map(split_map)
        train = assigned == "train"
        test = assigned == "test"
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("classifier", LinearSVC(C=1.0, max_iter=10000, random_state=seed)),
            ]
        )
        started = time.perf_counter()
        model.fit(features.loc[train], prepared.loc[train, "category"].astype(str))
        fit_seconds = time.perf_counter() - started
        pred = model.predict(features.loc[test])
        metrics = classification_metrics(prepared.loc[test, "category"].astype(str), pred, labels)
        rows.append(
            {
                "seed": seed,
                "feature_n": features.shape[1],
                "macro_f1_test": metrics["macro_f1"],
                "worst_class_recall_test": metrics["worst_class_recall"],
                "livedoor_homme_recall_test": metrics["per_class"]["livedoor-homme"]["recall"],
                "fit_seconds": fit_seconds,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "form_only_same_e1_splits.csv", index=False)
    aggregate = {
        column: _summary(frame[column])
        for column in (
            "macro_f1_test",
            "worst_class_recall_test",
            "livedoor_homme_recall_test",
            "fit_seconds",
        )
    }
    _write_json(aggregate, OUT / "form_only_summary.json")


def tune_baseline(config: Any, prepared: pd.DataFrame) -> None:
    labels = sorted(prepared["category"].astype(str).unique().tolist())
    separator = str(config.model.separator)
    text = prepared["title_norm"].astype(str) + separator + prepared["body_norm"].astype(str)
    split_maps = {
        seed: pd.read_csv(ROOT / "outputs" / "e4_stress" / f"seed{seed}" / "split_manifest.csv")
        .set_index("article_id")["split"]
        for seed in SEEDS
    }
    rows: list[dict[str, Any]] = []
    c_values = (0.1, 1.0, 10.0)

    def vectorize(seed: int, min_df: int) -> tuple[Any, Any, Any, np.ndarray, float, int]:
        assigned = prepared["article_id"].map(split_maps[seed])
        train = assigned == "train"
        validation = assigned == "validation"
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            min_df=min_df,
            max_df=1.0,
            sublinear_tf=True,
            dtype=np.float64,
        )
        started = time.perf_counter()
        train_matrix = vectorizer.fit_transform(text.loc[train])
        validation_matrix = vectorizer.transform(text.loc[validation])
        vectorizer_seconds = time.perf_counter() - started
        y_train = prepared.loc[train, "category"].astype(str).to_numpy()
        y_validation = prepared.loc[validation, "category"].astype(str).to_numpy()
        return train_matrix, validation_matrix, y_train, y_validation, vectorizer_seconds, len(vectorizer.vocabulary_)

    for seed in SEEDS:
        train_matrix, validation_matrix, y_train, y_validation, vec_seconds, vocabulary_n = vectorize(seed, 2)
        for c_value in c_values:
            classifier = LinearSVC(C=c_value, max_iter=10000, random_state=seed)
            started = time.perf_counter()
            classifier.fit(train_matrix, y_train)
            pred = classifier.predict(validation_matrix)
            classifier_seconds = time.perf_counter() - started
            metrics = classification_metrics(y_validation, pred, labels)
            rows.append(
                {
                    "stage": "C_grid",
                    "seed": seed,
                    "C": c_value,
                    "min_df": 2,
                    "macro_f1_validation": metrics["macro_f1"],
                    "worst_class_recall_validation": metrics["worst_class_recall"],
                    "livedoor_homme_recall_validation": metrics["per_class"]["livedoor-homme"]["recall"],
                    "vocabulary_n": vocabulary_n,
                    "vectorizer_seconds": vec_seconds,
                    "classifier_seconds": classifier_seconds,
                    "fit_seconds": vec_seconds + classifier_seconds,
                }
            )

    preliminary = pd.DataFrame(rows)
    chosen_c = float(
        preliminary[preliminary["stage"] == "C_grid"]
        .groupby("C")["macro_f1_validation"]
        .mean()
        .idxmax()
    )
    for seed in SEEDS:
        for min_df in (1, 2, 5):
            if min_df == 2:
                existing = preliminary[
                    (preliminary["stage"] == "C_grid")
                    & (preliminary["seed"] == seed)
                    & (preliminary["C"] == chosen_c)
                ].iloc[0].to_dict()
                existing["stage"] = "min_df_grid"
                rows.append(existing)
                continue
            train_matrix, validation_matrix, y_train, y_validation, vec_seconds, vocabulary_n = vectorize(
                seed, min_df
            )
            classifier = LinearSVC(C=chosen_c, max_iter=10000, random_state=seed)
            started = time.perf_counter()
            classifier.fit(train_matrix, y_train)
            pred = classifier.predict(validation_matrix)
            classifier_seconds = time.perf_counter() - started
            metrics = classification_metrics(y_validation, pred, labels)
            rows.append(
                {
                    "stage": "min_df_grid",
                    "seed": seed,
                    "C": chosen_c,
                    "min_df": min_df,
                    "macro_f1_validation": metrics["macro_f1"],
                    "worst_class_recall_validation": metrics["worst_class_recall"],
                    "livedoor_homme_recall_validation": metrics["per_class"]["livedoor-homme"]["recall"],
                    "vocabulary_n": vocabulary_n,
                    "vectorizer_seconds": vec_seconds,
                    "classifier_seconds": classifier_seconds,
                    "fit_seconds": vec_seconds + classifier_seconds,
                }
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "baseline_tuning_all_seeds.csv", index=False)
    aggregate = (
        frame.groupby(["stage", "C", "min_df"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1_validation", "mean"),
            macro_f1_std=("macro_f1_validation", "std"),
            wcr_mean=("worst_class_recall_validation", "mean"),
            livedoor_homme_recall_mean=("livedoor_homme_recall_validation", "mean"),
            vocabulary_mean=("vocabulary_n", "mean"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
    )
    aggregate.to_csv(OUT / "baseline_tuning_mean_std.csv", index=False)
    chosen_min_df = int(
        aggregate[aggregate["stage"] == "min_df_grid"]
        .sort_values(["macro_f1_mean", "min_df"], ascending=[False, True])
        .iloc[0]["min_df"]
    )
    _write_json(
        {
            "chosen_C_on_validation_mean": chosen_c,
            "chosen_min_df_on_validation_mean": chosen_min_df,
            "selection_note": "Sequential small-grid sensitivity analysis; the original official E1 remains unchanged.",
        },
        OUT / "baseline_tuning_selection.json",
    )


def evaluate_selected_tuned_test(
    config: Any,
    prepared: pd.DataFrame,
    c_value: float = 10.0,
    min_df: int = 5,
) -> None:
    """Evaluate the validation-selected small-grid setting on the untouched test splits."""

    labels = sorted(prepared["category"].astype(str).unique().tolist())
    separator = str(config.model.separator)
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        split_map = pd.read_csv(
            ROOT / "outputs" / "e4_stress" / f"seed{seed}" / "split_manifest.csv"
        ).set_index("article_id")["split"]
        assigned = prepared["article_id"].map(split_map)
        train = prepared[assigned == "train"]
        test = prepared[assigned == "test"]
        estimator = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(2, 4),
                        min_df=min_df,
                        max_df=1.0,
                        sublinear_tf=True,
                        dtype=np.float64,
                    ),
                ),
                (
                    "classifier",
                    LinearSVC(C=c_value, max_iter=10000, random_state=seed),
                ),
            ]
        )
        started = time.perf_counter()
        estimator.fit(compose_text(train, ["title", "body"], separator), train["category"].astype(str))
        fit_seconds = time.perf_counter() - started
        pred = estimator.predict(compose_text(test, ["title", "body"], separator))
        metrics = classification_metrics(test["category"].astype(str), pred, labels)
        rows.append(
            {
                "seed": seed,
                "C": c_value,
                "min_df": min_df,
                "macro_f1_test": metrics["macro_f1"],
                "worst_class_recall_test": metrics["worst_class_recall"],
                "livedoor_homme_recall_test": metrics["per_class"]["livedoor-homme"]["recall"],
                "vocabulary_n": len(estimator.named_steps["tfidf"].vocabulary_),
                "fit_seconds": fit_seconds,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "baseline_tuned_selected_test.csv", index=False)
    _write_json(
        {
            column: _summary(frame[column])
            for column in (
                "macro_f1_test",
                "worst_class_recall_test",
                "livedoor_homme_recall_test",
                "vocabulary_n",
                "fit_seconds",
            )
        },
        OUT / "baseline_tuned_selected_test_summary.json",
    )


def near_duplicate_audit_and_sensitivity(config: Any, prepared: pd.DataFrame) -> None:
    settings = config.data.near_duplicates.to_dict()
    settings["enabled"] = True
    grouped, meta = assign_near_duplicate_groups(prepared, settings)
    _write_json(meta, OUT / "near_duplicate_manifest_092.json")

    texts = (prepared["title_norm"] + "\n" + prepared["body_norm"]).astype(str)
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(int(settings["char_ngram"]), int(settings["char_ngram"])),
        min_df=int(settings["min_df"]),
        max_features=int(settings["max_features"]),
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    multi_ids = grouped.groupby("near_duplicate_group").filter(lambda group: len(group) > 1).index
    pairs: list[dict[str, Any]] = []
    for _, group in grouped.loc[multi_ids].groupby("near_duplicate_group"):
        indices = group.index.to_numpy(dtype=int)
        local = matrix[indices]
        similarities = (local @ local.T).toarray()
        for left in range(len(indices)):
            for right in range(left + 1, len(indices)):
                similarity = float(similarities[left, right])
                if similarity + 1e-7 < float(settings["cosine_threshold"]):
                    continue
                left_row = prepared.loc[indices[left]]
                right_row = prepared.loc[indices[right]]
                pairs.append(
                    {
                        "left_article_id": left_row["article_id"],
                        "right_article_id": right_row["article_id"],
                        "left_source_file": left_row["source_file"],
                        "right_source_file": right_row["source_file"],
                        "left_category": left_row["category"],
                        "right_category": right_row["category"],
                        "same_category": left_row["category"] == right_row["category"],
                        "same_title": left_row["title_norm"] == right_row["title_norm"],
                        "cosine_similarity": similarity,
                    }
                )
    pair_frame = pd.DataFrame(pairs).sort_values("cosine_similarity", ascending=False)
    for seed in SEEDS:
        split_map = pd.read_csv(
            ROOT / "outputs" / "e4_stress" / f"seed{seed}" / "split_manifest.csv"
        ).set_index("article_id")["split"]
        pair_frame[f"left_split_seed{seed}"] = pair_frame["left_article_id"].map(split_map)
        pair_frame[f"right_split_seed{seed}"] = pair_frame["right_article_id"].map(split_map)
        pair_frame[f"cross_split_seed{seed}"] = (
            pair_frame[f"left_split_seed{seed}"] != pair_frame[f"right_split_seed{seed}"]
        )
    pair_frame.to_csv(OUT / "near_duplicate_candidate_pairs_092.csv", index=False)

    cross_split_summary = [
        {
            "seed": seed,
            "candidate_pairs": int(len(pair_frame)),
            "cross_split_pairs": int(pair_frame[f"cross_split_seed{seed}"].sum()),
            "train_test_pairs": int(
                (
                    pair_frame[[f"left_split_seed{seed}", f"right_split_seed{seed}"]]
                    .apply(lambda row: set(row) == {"train", "test"}, axis=1)
                ).sum()
            ),
        }
        for seed in SEEDS
    ]
    pd.DataFrame(cross_split_summary).to_csv(OUT / "near_duplicate_cross_split_summary.csv", index=False)

    labels = sorted(prepared["category"].astype(str).unique().tolist())
    separator = str(config.model.separator)
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        assigned, split_meta = create_split(grouped, config.data.split, seed)
        train = assigned[assigned["split"] == "train"]
        test = assigned[assigned["split"] == "test"]
        estimator = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(2, 4),
                        min_df=2,
                        max_df=1.0,
                        sublinear_tf=True,
                        dtype=np.float64,
                    ),
                ),
                ("classifier", LinearSVC(C=1.0, max_iter=10000, random_state=seed)),
            ]
        )
        started = time.perf_counter()
        estimator.fit(compose_text(train, ["title", "body"], separator), train["category"].astype(str))
        fit_seconds = time.perf_counter() - started
        pred = estimator.predict(compose_text(test, ["title", "body"], separator))
        metrics = classification_metrics(test["category"].astype(str), pred, labels)
        original = pd.read_csv(
            ROOT / "outputs" / "e1_char_svm" / f"seed{seed}" / "experiment_results.csv"
        )
        original = original[original["experiment_id"] == "e1_char_svm"].iloc[0]
        rows.append(
            {
                "seed": seed,
                "split_id_near_grouped": split_meta["split_id"],
                "test_n_near_grouped": len(test),
                "macro_f1_original_exact_grouping": original["macro_f1_clean"],
                "macro_f1_near_grouped": metrics["macro_f1"],
                "macro_f1_difference": metrics["macro_f1"] - float(original["macro_f1_clean"]),
                "wcr_near_grouped": metrics["worst_class_recall"],
                "livedoor_homme_recall_near_grouped": metrics["per_class"]["livedoor-homme"]["recall"],
                "fit_seconds": fit_seconds,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "near_duplicate_grouping_sensitivity.csv", index=False)


def make_split_aware_figure() -> None:
    source = pd.read_csv(
        ROOT / "outputs" / "report_ready" / "master_summary" / "tables" / "official_metrics_mean_std.csv"
    )
    source = source[source["experiment_id"].isin(
        [
            "e1_char_svm",
            "e2_title",
            "e2_body",
            "e2_title_body",
            "e3_char_2_4",
            "e3_sudachi_a",
            "e3_sudachi_b",
            "e3_sudachi_c",
            "e4_marker_stress",
            "e5_masked_train",
        ]
    )].copy()
    labels = {
        "e1_char_svm": "E1 char SVM",
        "e2_title": "E2 title",
        "e2_body": "E2 body",
        "e2_title_body": "E2 title+body",
        "e3_char_2_4": "E3 char 2-4",
        "e3_sudachi_a": "E3 Sudachi A",
        "e3_sudachi_b": "E3 Sudachi B",
        "e3_sudachi_c": "E3 Sudachi C",
        "e4_marker_stress": "E4 clean-trained",
        "e5_masked_train": "E5 masked-trained",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharex=True)
    for axis, split_name, title, color in (
        (axes[0], "validation", "Validation: E2/E3 model-selection comparisons", "#2c7fb8"),
        (axes[1], "test", "Test: E1/E4/E5 locked evaluations", "#d95f0e"),
    ):
        part = source[source["evaluation_split"] == split_name].copy()
        y = np.arange(len(part))
        axis.barh(y - 0.17, part["macro_f1_clean_mean"], height=0.32, color=color, label="Macro-F1")
        axis.barh(
            y + 0.17,
            part["worst_class_recall_clean_mean"],
            height=0.32,
            color="#7f7f7f",
            hatch="//",
            label="Worst-class recall",
        )
        axis.set_yticks(y, [labels[value] for value in part["experiment_id"]])
        axis.invert_yaxis()
        axis.set_xlim(0.70, 1.00)
        axis.grid(axis="x", alpha=0.25)
        axis.set_title(title)
        axis.set_xlabel("Mean score across three seeds")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    destination = OUT / "official_clean_metrics_split_aware.png"
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument("--skip-near-duplicate-sensitivity", action="store_true")
    parser.add_argument("--selected-tuned-test-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    config, prepared, masked, deleted, rules, manifest = _load_common()
    if args.selected_tuned_test_only:
        evaluate_selected_tuned_test(config, prepared)
        return
    e4_summary = analyze_e4(config, prepared, masked, deleted)
    matcher_boundary_audit(prepared, rules, str(config.markers.placeholder))
    analyze_form_only(config, prepared)
    if not args.skip_tuning:
        tune_baseline(config, prepared)
        evaluate_selected_tuned_test(config, prepared)
    if not args.skip_near_duplicate_sensitivity:
        near_duplicate_audit_and_sensitivity(config, prepared)
    make_split_aware_figure()
    _write_json(
        {
            "created_by": "tools/analyze_review_feedback.py",
            "git_revision": _git_revision(),
            "dataset_sha256": manifest["sha256"],
            "reviewed_rule_file": manifest["path"],
            "reviewed_rule_ids": manifest["approved_rule_ids"],
            "practical_margin_macro_f1": PRACTICAL_MARGIN,
            "e4": e4_summary,
        },
        OUT / "analysis_manifest.json",
    )


if __name__ == "__main__":
    main()
