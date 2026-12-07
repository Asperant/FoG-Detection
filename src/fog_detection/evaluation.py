"""Leakage-aware subject splits, binary metrics, OOF validation, and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def make_splits(metadata: pd.DataFrame, seed: int = 42, outer_folds: int = 5) -> list[dict[str, Any]]:
    y = metadata["label"].to_numpy(dtype=np.int64)
    groups = metadata["subject_id"].to_numpy(dtype=np.int64)
    subjects = sorted(set(groups.tolist()))
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Window dataset must contain both classes")
    outer = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    folds = []
    seen_test_subjects: list[int] = []
    for fold_number, (remaining_indices, test_indices) in enumerate(outer.split(np.zeros(len(y)), y, groups), start=1):
        remaining_subjects = sorted(set(groups[remaining_indices].tolist()))
        test_subjects = sorted(set(groups[test_indices].tolist()))
        if set(remaining_subjects) & set(test_subjects):
            raise AssertionError("Patient leakage in outer fold")
        # A separate patient-held-out validation group, selected using only the
        # remaining training candidates and labels, never test data.
        rem_y, rem_groups = y[remaining_indices], groups[remaining_indices]
        val_candidates = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + fold_number)
        options = []
        for tr_local, va_local in val_candidates.split(np.zeros(len(rem_y)), rem_y, rem_groups):
            val_classes = set(rem_y[va_local].tolist())
            train_classes = set(rem_y[tr_local].tolist())
            if val_classes == {0, 1} and train_classes == {0, 1}:
                val_count = len(va_local)
                val_subjects = tuple(sorted(set(rem_groups[va_local].tolist())))
                score = abs(val_count / len(rem_y) - 0.20)
                options.append((score, val_subjects, tr_local, va_local))
        if not options:
            raise ValueError(f"Could not create two-class patient validation split for fold {fold_number}")
        _, val_subjects, _, _ = min(options, key=lambda x: (x[0], x[1]))
        val_mask = np.isin(groups[remaining_indices], val_subjects)
        val_indices = remaining_indices[val_mask]
        train_indices = remaining_indices[~val_mask]
        train_subjects = sorted(set(groups[train_indices].tolist()))
        val_subjects = sorted(set(groups[val_indices].tolist()))
        if (set(train_subjects) & set(val_subjects)) or (set(train_subjects) & set(test_subjects)) or (set(val_subjects) & set(test_subjects)):
            raise AssertionError("Patient leakage among train/validation/test")
        if set(y[train_indices]) != {0, 1} or set(y[val_indices]) != {0, 1} or set(y[test_indices]) != {0, 1}:
            raise ValueError(f"Fold {fold_number} has a single-class split")
        folds.append({"fold": fold_number, "train_indices": train_indices.tolist(), "validation_indices": val_indices.tolist(), "test_indices": test_indices.tolist(), "train_subjects": train_subjects, "validation_subjects": val_subjects, "test_subjects": test_subjects, "train_class_counts": {str(k): int(v) for k, v in pd.Series(y[train_indices]).value_counts().sort_index().items()}, "validation_class_counts": {str(k): int(v) for k, v in pd.Series(y[val_indices]).value_counts().sort_index().items()}, "test_class_counts": {str(k): int(v) for k, v in pd.Series(y[test_indices]).value_counts().sort_index().items()}})
        seen_test_subjects.extend(test_subjects)
    if sorted(seen_test_subjects) != subjects or len(seen_test_subjects) != len(set(seen_test_subjects)):
        raise AssertionError("Each windowed subject must appear in exactly one outer test fold")
    return folds


def save_split_manifest(folds: list[dict[str, Any]], path: Path, split_key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = []
    for fold in folds:
        clean.append({key: value for key, value in fold.items() if not key.endswith("_indices")})
    path.write_text(json.dumps({"split_key": split_key, "seed": 42, "outer_folds": 5, "subject_level": True, "folds": clean}, indent=2) + "\n", encoding="utf-8")


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, probability: np.ndarray | None = None) -> dict[str, Any]:
    y_true, y_pred = np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    div = lambda num, den: float(num / den) if den else None
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    roc_auc = average_precision = None
    if probability is not None and len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, probability))
        average_precision = float(average_precision_score(y_true, probability))
    return {"n": int(len(y_true)), "accuracy": float((tp + tn) / len(y_true)) if len(y_true) else None, "precision": precision, "recall_sensitivity": recall, "specificity": specificity, "f1": f1, "roc_auc": roc_auc, "average_precision": average_precision, "balanced_accuracy": balanced, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "miss_rate": div(fn, tp + fn), "false_alarm_rate": div(fp, tn + fp)}


def summarize_metrics(fold_results: list[dict[str, Any]], oof: pd.DataFrame) -> dict[str, Any]:
    metric_keys = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "average_precision", "balanced_accuracy", "miss_rate", "false_alarm_rate"]
    fold_summary = {}
    for key in metric_keys:
        values = [r[key] for r in fold_results if r.get(key) is not None]
        fold_summary[key] = {"mean": float(np.mean(values)) if values else None, "std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None)}
    pooled = binary_metrics(oof["true_label"], oof["predicted_label"], oof["predicted_probability"])
    return {"fold_mean_and_sample_std": fold_summary, "pooled_oof": pooled, "confusion_matrix": [[pooled["tn"], pooled["fp"]], [pooled["fn"], pooled["tp"]]]}


def validate_oof(frame: pd.DataFrame, expected_window_ids: set[int], models: list[str]) -> None:
    for model in models:
        subset = frame.loc[frame["model"] == model, "window_id"]
        if subset.duplicated().any() or set(subset.astype(int)) != expected_window_ids:
            raise AssertionError(f"OOF predictions are incomplete or duplicated for {model}")
    base = set(frame.loc[frame["model"] == models[0], "window_id"].astype(int))
    for model in models[1:]:
        if set(frame.loc[frame["model"] == model, "window_id"].astype(int)) != base:
            raise AssertionError("Models do not share test windows")


def plot_confusion(metrics: dict[str, Any], title: str, path: Path) -> None:
    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No-FoG", "FoG"], yticklabels=["No-FoG", "FoG"], xlabel="Predicted", ylabel="True", title=title)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center", color="black")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
