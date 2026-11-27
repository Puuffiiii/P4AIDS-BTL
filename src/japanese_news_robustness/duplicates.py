"""Optional unsupervised near-duplicate grouping before supervised splitting."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def assign_near_duplicate_groups(
    frame: pd.DataFrame,
    config: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Group connected pairs above a char-shingle cosine threshold.

    The operation is label-agnostic. Its threshold must be validated on sampled
    pairs before enabling it for a final experiment.
    """

    settings = config or {}
    enabled = bool(settings.get("enabled", False))
    result = frame.copy()
    if not enabled:
        result["near_duplicate_group"] = result["exact_duplicate_group"].astype(str)
        return result, {
            "enabled": False,
            "method": "exact_duplicates_only",
            "candidate_pairs": 0,
            "near_duplicate_groups": 0,
        }

    threshold = float(settings.get("cosine_threshold", 0.92))
    if not 0.0 < threshold <= 1.0:
        raise ValueError("near-duplicate cosine_threshold must be in (0, 1]")
    ngram = int(settings.get("char_ngram", 5))
    texts = (frame["title_norm"] + "\n" + frame["body_norm"]).astype(str).tolist()
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(ngram, ngram),
        min_df=int(settings.get("min_df", 2)),
        max_features=settings.get("max_features", 100000),
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=-1)
    neighbors.fit(matrix)
    distances, indices = neighbors.radius_neighbors(
        matrix,
        radius=max(0.0, 1.0 - threshold),
        return_distance=True,
        sort_results=True,
    )
    union = _UnionFind(len(frame))
    candidate_pairs = 0
    for left, (row_distances, row_indices) in enumerate(zip(distances, indices, strict=True)):
        for distance, right in zip(row_distances, row_indices, strict=True):
            right = int(right)
            if right <= left or 1.0 - float(distance) < threshold:
                continue
            union.union(left, right)
            candidate_pairs += 1

    for _, indices_for_hash in frame.groupby("exact_duplicate_group").groups.items():
        index_list = list(indices_for_hash)
        for index in index_list[1:]:
            union.union(int(index_list[0]), int(index))

    members: dict[int, list[str]] = {}
    for position, article_id in enumerate(frame["article_id"].astype(str)):
        members.setdefault(union.find(position), []).append(article_id)
    group_names = {
        root: "near_" + hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()[:20]
        for root, ids in members.items()
    }
    result["near_duplicate_group"] = [group_names[union.find(index)] for index in range(len(frame))]
    multi_groups = sum(len(ids) > 1 for ids in members.values())
    return result, {
        "enabled": True,
        "method": "char_tfidf_cosine_connected_components",
        "char_ngram": ngram,
        "cosine_threshold": threshold,
        "candidate_pairs": candidate_pairs,
        "near_duplicate_groups": int(multi_groups),
        "largest_group": int(max(map(len, members.values()), default=0)),
    }
