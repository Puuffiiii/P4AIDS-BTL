"""Text composition, vectorizer factories, linear baselines, and feature audit."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .audit import assert_no_forbidden_features


class ModelingError(ValueError):
    """Raised when a representation or estimator configuration is invalid."""


class SudachiTokenizer:
    """Pickle-friendly lazy Sudachi tokenizer for split modes A, B, or C."""

    def __init__(self, mode: str = "C") -> None:
        normalized = mode.upper()
        if normalized not in {"A", "B", "C"}:
            raise ModelingError(f"Sudachi mode must be A, B, or C; got {mode!r}")
        self.mode = normalized
        self._tokenizer: Any = None
        self._split_mode: Any = None

    def _initialize(self) -> None:
        if self._tokenizer is not None:
            return
        try:
            from sudachipy import dictionary, tokenizer
        except ImportError as exc:
            raise ModelingError(
                "Sudachi representation requires the optional dependencies: "
                "pip install -e '.[sudachi]'"
            ) from exc
        self._tokenizer = dictionary.Dictionary().create()
        self._split_mode = getattr(tokenizer.Tokenizer.SplitMode, self.mode)

    def __call__(self, text: str) -> list[str]:
        self._initialize()
        return [morpheme.normalized_form() for morpheme in self._tokenizer.tokenize(text, self._split_mode)]

    def __getstate__(self) -> dict[str, Any]:
        return {"mode": self.mode, "_tokenizer": None, "_split_mode": None}


def compose_text(
    frame: pd.DataFrame,
    fields: Sequence[str],
    separator: str = "\n[BODY]\n",
    masked: bool = False,
) -> pd.Series:
    """Compose model text only from approved title/body fields."""

    assert_no_forbidden_features(fields)
    columns = {
        "title": "title_masked" if masked else "title_norm",
        "body": "body_masked" if masked else "body_norm",
    }
    missing = [columns[field] for field in fields if columns[field] not in frame.columns]
    if missing:
        raise ModelingError(f"Missing prepared text columns: {missing}")
    parts = [frame[columns[field]].fillna("").astype(str) for field in fields]
    text = parts[0]
    for part in parts[1:]:
        text = text + separator + part
    return text


def _vectorizer(model_config: Mapping[str, Any], representation_override: Mapping[str, Any] | None = None) -> TfidfVectorizer:
    vectorizer_config = dict(model_config.get("vectorizer", {}))
    override = dict(representation_override or {})
    representation = str(override.get("representation", model_config.get("representation", "char")))
    ngram_range = override.get("ngram_range", vectorizer_config.get("ngram_range", [2, 4]))
    common = {
        "ngram_range": tuple(int(value) for value in ngram_range),
        "min_df": vectorizer_config.get("min_df", 2),
        "max_df": vectorizer_config.get("max_df", 1.0),
        "sublinear_tf": bool(vectorizer_config.get("sublinear_tf", True)),
        "max_features": vectorizer_config.get("max_features"),
        "dtype": np.float64,
    }
    if representation == "char":
        return TfidfVectorizer(analyzer="char", **common)
    if representation == "sudachi":
        mode = str(override.get("mode", model_config.get("sudachi_mode", "C")))
        common["ngram_range"] = tuple(int(value) for value in override.get("ngram_range", [1, 2]))
        return TfidfVectorizer(
            analyzer="word",
            tokenizer=SudachiTokenizer(mode),
            token_pattern=None,
            lowercase=False,
            **common,
        )
    raise ModelingError(f"Unsupported representation: {representation!r}")


def build_estimator(
    model_config: Mapping[str, Any],
    seed: int,
    kind: str | None = None,
    representation_override: Mapping[str, Any] | None = None,
) -> Any:
    """Build the dummy or TF-IDF + linear SVM baseline."""

    estimator_kind = kind or str(model_config.get("classifier", "linear_svc"))
    if estimator_kind == "dummy":
        return DummyClassifier(strategy="most_frequent", random_state=seed)
    if estimator_kind != "linear_svc":
        raise ModelingError(f"Unsupported classifier: {estimator_kind!r}")
    svm = dict(model_config.get("linear_svc", {}))
    classifier = LinearSVC(
        C=float(svm.get("C", 1.0)),
        class_weight=svm.get("class_weight"),
        max_iter=int(svm.get("max_iter", 10000)),
        random_state=seed,
    )
    return Pipeline(
        [
            ("tfidf", _vectorizer(model_config, representation_override)),
            ("classifier", classifier),
        ]
    )


@dataclass
class FitResult:
    """A fitted estimator plus measured wall-clock duration."""

    estimator: Any
    fit_seconds: float


def fit_estimator(estimator: Any, texts: Sequence[str], labels: Sequence[str]) -> FitResult:
    """Fit one estimator and measure elapsed wall-clock time."""

    started = time.perf_counter()
    estimator.fit(texts, labels)
    return FitResult(estimator=estimator, fit_seconds=time.perf_counter() - started)


def predict_timed(estimator: Any, texts: Sequence[str]) -> tuple[np.ndarray, float]:
    """Predict labels and return elapsed wall-clock time."""

    started = time.perf_counter()
    predictions = np.asarray(estimator.predict(texts), dtype=str)
    return predictions, time.perf_counter() - started


def top_linear_features(estimator: Any, top_k: int = 20) -> pd.DataFrame:
    """Return top positive and negative coefficients per class for audit only."""

    if not isinstance(estimator, Pipeline):
        return pd.DataFrame(columns=["class", "direction", "rank", "feature", "coefficient"])
    vectorizer = estimator.named_steps["tfidf"]
    classifier = estimator.named_steps["classifier"]
    names = np.asarray(vectorizer.get_feature_names_out())
    coefficients = np.asarray(classifier.coef_)
    classes = np.asarray(classifier.classes_)
    if coefficients.shape[0] == 1 and len(classes) == 2:
        coefficients = np.vstack([-coefficients[0], coefficients[0]])
    rows: list[dict[str, Any]] = []
    for class_index, label in enumerate(classes):
        weights = coefficients[class_index]
        positive = np.argsort(weights)[-top_k:][::-1]
        negative = np.argsort(weights)[:top_k]
        for direction, indices in (("positive", positive), ("negative", negative)):
            for rank, index in enumerate(indices, start=1):
                rows.append(
                    {
                        "class": str(label),
                        "direction": direction,
                        "rank": rank,
                        "feature": str(names[index]),
                        "coefficient": float(weights[index]),
                    }
                )
    return pd.DataFrame(rows)
