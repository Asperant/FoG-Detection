"""Fold-local discretized mRMR-MID feature selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mutual_info_score


class DiscretizedMRMR:
    """MID selector using train-fitted quantile boundaries and mutual_info_score."""

    def __init__(self, n_features: int = 30, n_bins: int = 10):
        self.n_features = n_features
        self.n_bins = n_bins
        self.indices_: np.ndarray | None = None
        self.scores_: list[dict[str, float | int | str]] = []
        self.boundaries_: list[np.ndarray] = []

    def fit(self, x: np.ndarray, y: np.ndarray, feature_names: list[str] | None = None) -> "DiscretizedMRMR":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if x.ndim != 2 or len(x) != len(y):
            raise ValueError("x must be 2D and aligned with y")
        names = feature_names or [f"feature_{i}" for i in range(x.shape[1])]
        if len(names) != x.shape[1]:
            raise ValueError("feature_names length mismatch")
        if not np.isfinite(x).all():
            raise ValueError("mRMR input contains non-finite values")
        discrete = []
        self.boundaries_ = []
        candidate_indices = []
        relevance = []
        for i in range(x.shape[1]):
            column = x[:, i]
            if np.all(column == column[0]):
                self.boundaries_.append(np.array([], dtype=np.float64))
                continue
            quantiles = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            edges = np.unique(np.quantile(column, quantiles))
            bins = np.searchsorted(edges, column, side="right").astype(np.int16)
            self.boundaries_.append(edges)
            candidate_indices.append(i)
            discrete.append(bins)
            relevance.append(float(mutual_info_score(y, bins)))
        if not candidate_indices:
            raise ValueError("No non-constant features available for mRMR")

        # Pairwise redundancy does not depend on the selection iteration. Cache
        # it once instead of recomputing the same mutual information at every
        # rank (which otherwise grows quadratically with the requested count).
        redundancy_matrix = np.zeros((len(candidate_indices), len(candidate_indices)), dtype=np.float64)
        for left in range(len(candidate_indices)):
            for right in range(left):
                value = mutual_info_score(discrete[left], discrete[right])
                redundancy_matrix[left, right] = value
                redundancy_matrix[right, left] = value

        remaining = list(range(len(candidate_indices)))
        selected_local: list[int] = []
        ranking: list[dict[str, float | int | str]] = []
        limit = min(self.n_features, len(remaining))
        for rank in range(limit):
            scored = []
            for local in remaining:
                redundancy = float(np.mean([redundancy_matrix[local, prior] for prior in selected_local])) if selected_local else 0.0
                score = relevance[local] - redundancy
                scored.append((score, relevance[local], -candidate_indices[local], local, redundancy))
            score, rel, _, best, redundancy = max(scored)
            selected_local.append(best)
            remaining.remove(best)
            global_index = candidate_indices[best]
            ranking.append({"rank": rank + 1, "feature": names[global_index], "index": int(global_index), "mrmr_mid_score": float(score), "mutual_information_target": float(rel), "mean_redundancy": float(redundancy)})
        self.indices_ = np.asarray([candidate_indices[i] for i in selected_local], dtype=np.int64)
        self.scores_ = ranking
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.indices_ is None:
            raise RuntimeError("mRMR selector has not been fitted")
        return np.asarray(x)[:, self.indices_]


def training_cache_key(window_ids: list[int], n_features: int, n_bins: int, feature_cache_key: str = "") -> str:
    payload = json.dumps({"training_window_ids": sorted(map(int, window_ids)), "n_features": n_features, "n_bins": n_bins, "feature_cache_key": feature_cache_key}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def save_ranking(selector: DiscretizedMRMR, path: Path, cache_key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cache_key": cache_key, "method": "discretized quantile MI mRMR-MID", "ranking": selector.scores_}, indent=2) + "\n", encoding="utf-8")
