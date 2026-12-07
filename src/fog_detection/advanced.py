"""Leakage-aware advanced experiments isolated from the original baseline."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import time
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from fog_detection.evaluation import binary_metrics, make_splits
from fog_detection.experiment import verify_raw_checksums
from fog_detection.features import extract_features
from fog_detection.models import FoGCNN, predict_cnn
from fog_detection.selection import DiscretizedMRMR

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = np.round(np.arange(0.05, 0.9501, 0.025), 3).tolist()
FEATURE_COUNTS = [10, 20, 30, 50, 80, 120]
RAW_EVENT_MIN_COVERAGE = 0.5
UNSCORED_PREDICTION_OVERLAP_FRACTION = 0.5
EVENT_OVERLAP_FRACTION_EPSILON = 1e-9
SENSOR_CONFIGS = {
    "S1_all_24": lambda name: True,
    "S2_both_ankles_12": lambda name: name.startswith(("ankleL_", "ankleR_")),
    "S3_left_ankle_6": lambda name: name.startswith("ankleL_"),
    "S4_right_ankle_6": lambda name: name.startswith("ankleR_"),
    "S5_left_ankle_gyro_3": lambda name: name.startswith("ankleL_gyro_"),
    "S6_right_ankle_gyro_3": lambda name: name.startswith("ankleR_gyro_"),
    "S7_all_accelerometers_12": lambda name: "_acc_" in name,
    "S8_all_gyroscopes_12": lambda name: "_gyro_" in name,
}


def select_threshold(y_true: np.ndarray, probability: np.ndarray, thresholds: list[float] | None = None) -> tuple[float, list[dict[str, float]]]:
    """Select threshold on validation labels only; ties choose highest threshold."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float64)
    if y_true.shape != probability.shape or not np.isfinite(probability).all():
        raise ValueError("threshold inputs must be finite and aligned")
    grid = THRESHOLDS if thresholds is None else thresholds
    curve = []
    for threshold in grid:
        pred = (probability >= threshold).astype(np.int64)
        curve.append({"threshold": float(threshold), "f1": float(f1_score(y_true, pred, zero_division=0))})
    best_f1 = max(row["f1"] for row in curve)
    best_threshold = max(row["threshold"] for row in curve if row["f1"] == best_f1)
    return float(best_threshold), curve


def _json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _save_stage_config(stage: str, payload: dict[str, Any]) -> None:
    path = ROOT / "artifacts/results/advanced" / stage / "experiment_config.json"
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError(f"Existing configuration differs at {path}; preserve outputs and use a new run directory")
    else:
        _json(path, payload)


def _config_payload(metadata: pd.DataFrame, channels: list[str], features: list[str], folds: list[dict[str, Any]]) -> dict[str, Any]:
    manifest = json.loads((ROOT / "data/raw/download_manifest.json").read_text())
    baseline = json.loads((ROOT / "artifacts/results/experiment_summary.json").read_text())
    checkpoint_hashes = {}
    for path in sorted((ROOT / "artifacts/models").glob("D*")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint_hashes[path.name] = digest
    fold_info = [{key: fold[key] for key in ("fold", "train_subjects", "validation_subjects", "test_subjects")} for fold in folds]
    return {
        "schema_version": 1,
        "seed": 42,
        "purpose": "exploratory model development; previous baseline test folds have been inspected; not an independent untouched external test set",
        "window_count": len(metadata),
        "window_ids_sha256": hashlib.sha256(np.asarray(metadata.window_id, dtype=np.int64).tobytes()).hexdigest(),
        "feature_count": len(features),
        "feature_names": features,
        "channels": channels,
        "folds": fold_info,
        "dataset_checksums": manifest["files"],
        "baseline_metrics": {name: row["pooled_oof"] for name, row in baseline["model_summaries"].items()},
        "baseline_checkpoint_sha256": checkpoint_hashes,
        "thresholds": THRESHOLDS,
        "threshold_tie_break": "highest threshold among equal validation F1 scores",
        "D5_rf_candidates": _rf_candidates(),
        "D6_feature_counts": FEATURE_COUNTS,
        "D7_cnn_candidates": [
            {"learning_rate": .001, "dropout": .3, "weight_decay": .0001, "batch_size": 64, "baseline": True},
            {"learning_rate": .0003, "dropout": .3, "weight_decay": .0001, "batch_size": 64},
            {"learning_rate": .003, "dropout": .3, "weight_decay": .0001, "batch_size": 64},
            {"learning_rate": .001, "dropout": .2, "weight_decay": .0001, "batch_size": 64},
            {"learning_rate": .001, "dropout": .5, "weight_decay": .0001, "batch_size": 64},
            {"learning_rate": .001, "dropout": .3, "weight_decay": .001, "batch_size": 64},
            {"learning_rate": .001, "dropout": .3, "weight_decay": .0001, "batch_size": 32},
            {"learning_rate": .0003, "dropout": .5, "weight_decay": .001, "batch_size": 32},
        ],
        "D7_training": {"optimizer": "AdamW", "max_epochs": 40, "early_stopping_patience": 8, "checkpoint_selection": "validation F1 at threshold 0.5"},
        "D8_multiscale": {"kernels": [3, 7, 15], "branch_channels": 16, "common_channels": [64, 96], "dropout": .3, "optimizer": "AdamW", "learning_rate": .001, "weight_decay": .0001, "batch_size": 64, "max_epochs": 30, "patience": 5},
        "D9_losses": ["unweighted_bce", "weighted_bce_training_pos_weight", "focal_gamma_1_alpha_none", "focal_gamma_2_alpha_none"],
        "D9_training": {"architecture": "baseline 1D-CNN", "learning_rate": .001, "dropout": .3, "weight_decay": .0001, "batch_size": 64, "max_epochs": 30, "patience": 5},
        "D10_xgboost_candidates": [dict(zip(("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree"), row)) for row in [
            (200, 3, .03, .8, .8), (200, 5, .1, 1., 1.), (400, 3, .1, .8, 1.), (400, 5, .03, 1., .8),
            (200, 7, .03, 1., 1.), (400, 7, .1, .8, .8), (200, 3, .1, 1., .8), (400, 5, .1, .8, 1.)]],
        "D11_ensemble_weight_grid": {"step": .25, "models": ["RF", "XGBoost", "CNN"], "select_on": "validation F1"},
        "D13_temporal_candidates": ["none", "causal_mean_3", "causal_mean_5", "causal_median_3", "two_consecutive_positive"],
        "D14_event_matching": {"minimum_temporal_overlap": .5, "match_rule": "one-to-one maximum overlap within same subject/session/task/segment", "offline_onset_difference_not_realtime_latency": True},
        "D12_sensor_configs": {name: [ch for ch in channels if predicate(ch)] for name, predicate in SENSOR_CONFIGS.items()},
    }


def _rf_candidates() -> list[dict[str, Any]]:
    baseline = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"}
    grid = list(itertools.product([200, 400], [8, 16, None], [1, 2, 5], ["sqrt", 0.5], [None, "balanced"]))
    rows = [dict(zip(("n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"), values)) for values in grid]
    rows = [row for row in rows if row != baseline]
    random.Random(42).shuffle(rows)
    return [baseline, *rows[:11]]


def _load_inputs() -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str], list[str], list[dict[str, Any]]]:
    processed = ROOT / "data/processed"
    windows = np.load(processed / "windows.npz", allow_pickle=False)["windows"]
    metadata = pd.read_csv(processed / "window_metadata.csv")
    cache = np.load(processed / "cache/features.npz", allow_pickle=False)
    feature_matrix = cache["features"].astype(np.float64)
    feature_names = cache["names"].tolist()
    preprocessing = json.loads((processed / "preprocessing_summary.json").read_text())
    channels = preprocessing["selected_channels"]
    if len(windows) != 8988 or len(metadata) != 8988:
        raise ValueError("Advanced runs require the baseline 8,988-window set")
    folds = make_splits(metadata, seed=42, outer_folds=5)
    return windows, feature_matrix, metadata, channels, feature_names, folds


def initialize_advanced() -> dict[str, Any]:
    """Write an immutable experiment plan before fitting any advanced model."""
    windows, features, metadata, channels, feature_names, folds = _load_inputs()
    result_root = ROOT / "artifacts/results/advanced"
    model_root = ROOT / "artifacts/models/advanced"
    figure_root = ROOT / "artifacts/figures/advanced"
    for root in (result_root, model_root, figure_root):
        root.mkdir(parents=True, exist_ok=True)
    checksums = verify_raw_checksums(ROOT / "data/raw")
    payload = _config_payload(metadata, channels, feature_names, folds)
    payload["verified_raw_checksums"] = checksums
    plan_path = result_root / "experiment_config.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        if previous != payload:
            raise ValueError("Existing advanced configuration differs; preserve outputs and use a new advanced run directory")
    else:
        _json(plan_path, payload)
    return payload


def _threshold_metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    return binary_metrics(y, (probability >= threshold).astype(np.int64), probability)


def _frame(metadata: pd.DataFrame, indices: np.ndarray, fold: int, role: str, probability: np.ndarray, threshold: float = 0.5, optimized_threshold: float | None = None) -> pd.DataFrame:
    subset = metadata.iloc[indices]
    out = subset[["window_id", "subject_id", "session_id", "task_id", "segment_id", "start_timestamp", "end_timestamp", "label"]].copy()
    out = out.rename(columns={"label": "true_label"})
    out.insert(0, "role", role)
    out.insert(0, "fold", fold)
    out["probability"] = probability
    out["pred_fixed_050"] = (probability >= threshold).astype(np.int64)
    if optimized_threshold is not None:
        out["pred_optimized"] = (probability >= optimized_threshold).astype(np.int64)
    return out


def _paths(stage: str, fold: int) -> tuple[Path, Path, Path, Path]:
    result = ROOT / "artifacts/results/advanced" / stage
    model = ROOT / "artifacts/models/advanced" / stage
    return result / f"fold_{fold}.json", result / f"fold_{fold}_validation.csv", result / f"fold_{fold}_test.csv", model / f"fold_{fold}.joblib"


def _cached(stage: str, fold: int, run_key: str) -> dict[str, Any] | None:
    metrics_path, val_path, test_path, model_path = _paths(stage, fold)
    model_exists = model_path.exists() or model_path.with_suffix(".pt").exists() or model_path.with_suffix(".json").exists()
    if not all(path.exists() for path in (metrics_path, val_path, test_path)) or not model_exists:
        return None
    payload = json.loads(metrics_path.read_text())
    if payload.get("run_key") == run_key:
        return payload
    raise ValueError(f"Incompatible cached output at {metrics_path}; use a separate run directory")


def _save_fold(stage: str, fold: int, payload: dict[str, Any], val_frame: pd.DataFrame, test_frame: pd.DataFrame, model_path: Path) -> None:
    metrics_path, val_path, test_path, _ = _paths(stage, fold)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    _json(metrics_path, payload)
    val_frame.to_csv(val_path, index=False)
    test_frame.to_csv(test_path, index=False)


def _run_key(config: dict[str, Any], stage: str, fold: int, details: Any = None) -> str:
    body = {"config": config, "stage": stage, "fold": fold, "details": details}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _baseline_probabilities(windows: np.ndarray, feature_matrix: np.ndarray, features: list[str], fold: dict[str, Any]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    number = fold["fold"]
    vi, ti = np.asarray(fold["validation_indices"]), np.asarray(fold["test_indices"])
    outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model_name in ("D1_RF_all_features", "D2_RF_mRMR"):
        model_path = ROOT / "artifacts/models" / f"{model_name}_fold{number}.joblib"
        bundle = joblib.load(model_path)
        indices = np.asarray([features.index(name) for name in bundle["features"]], dtype=np.int64)
        outputs[model_name] = (bundle["model"].predict_proba(feature_matrix[vi][:, indices])[:, 1], bundle["model"].predict_proba(feature_matrix[ti][:, indices])[:, 1])
    checkpoint_path = ROOT / "artifacts/models" / f"D3_1D_CNN_fold{number}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = FoGCNN(int(checkpoint["channels"]))
    model.load_state_dict(checkpoint["state_dict"])
    probability_v, _ = predict_cnn(model, windows, vi, checkpoint_path)
    probability_t, _ = predict_cnn(model, windows, ti, checkpoint_path)
    outputs["D3_1D_CNN"] = probability_v, probability_t
    return outputs


def run_d4_threshold_optimization(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    windows, features, metadata, channels, names, folds = _load_inputs()
    y = metadata.label.to_numpy(np.int64)
    outputs = []
    for fold in folds:
        number = fold["fold"]
        vi, ti = np.asarray(fold["validation_indices"]), np.asarray(fold["test_indices"])
        predictions = _baseline_probabilities(windows, features, names, fold)
        for model_name, (val_prob, test_prob) in predictions.items():
            stage = f"D4_threshold/{model_name}"
            key = _run_key(config, stage, number)
            cached = _cached(stage, number, key)
            if cached:
                outputs.append(cached)
                continue
            threshold, curve = select_threshold(y[vi], val_prob)
            fixed, tuned = _threshold_metrics(y[ti], test_prob, .5), _threshold_metrics(y[ti], test_prob, threshold)
            if not (np.isclose(fixed["roc_auc"], tuned["roc_auc"]) and np.isclose(fixed["average_precision"], tuned["average_precision"])):
                raise AssertionError("Changing threshold unexpectedly changed probability ranking metrics")
            source_model_path = ROOT / "artifacts/models" / f"{model_name}_fold{number}.pt" if model_name == "D3_1D_CNN" else ROOT / "artifacts/models" / f"{model_name}_fold{number}.joblib"
            model_path = _paths(stage, number)[3]
            payload = {"run_key": key, "experiment": "D4_threshold_optimization", "model": model_name, "fold": number, "validation_threshold": threshold, "validation_f1": max(x["f1"] for x in curve), "threshold_tie_break": config["threshold_tie_break"], "validation_curve": curve, "fixed_050_test": fixed, "optimized_test": tuned, "delta": {metric: (tuned[metric] - fixed[metric] if tuned[metric] is not None and fixed[metric] is not None else None) for metric in ("precision", "recall_sensitivity", "specificity", "f1", "accuracy")}, "threshold_invariant_metrics_verified": True, "source_checkpoint": str(source_model_path)}
            _save_fold(stage, number, payload, _frame(metadata, vi, number, "validation", val_prob, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_prob, optimized_threshold=threshold), model_path)
            _json(model_path, {"source_checkpoint": str(source_model_path), "sha256": hashlib.sha256(source_model_path.read_bytes()).hexdigest(), "reused_without_modification": True})
            outputs.append(payload)
            print(f"D4 fold {number} {model_name}: threshold={threshold:.3f}, test F1 {fixed['f1']:.3f}->{tuned['f1']:.3f}", flush=True)
    _plot_d4(outputs)
    return outputs


def _fit_rf(x: np.ndarray, y: np.ndarray, parameters: dict[str, Any], seed: int = 42) -> tuple[RandomForestClassifier, float]:
    model = RandomForestClassifier(**parameters, random_state=seed, n_jobs=4)
    start = time.perf_counter()
    model.fit(x, y)
    return model, time.perf_counter() - start


def select_feature_count(validation_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the smallest feature count among validation-F1 ties."""
    if not validation_rows:
        raise ValueError("validation_rows cannot be empty")
    return max(validation_rows, key=lambda row: (row["validation_f1"], -row["k"]))


def _run_rf_selection_stage(stage: str, selector_kind: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    windows, matrix, metadata, channels, feature_names, folds = _load_inputs()
    y = metadata.label.to_numpy(np.int64)
    payloads = []
    for fold in folds:
        number = fold["fold"]
        tr, vi, ti = (np.asarray(fold[key], dtype=np.int64) for key in ("train_indices", "validation_indices", "test_indices"))
        if selector_kind == "count":
            rank_path = ROOT / "artifacts/results/advanced/D6_mrmr/rankings" / f"fold_{number}.json"
            rank_key = _run_key(config, "D6_mrmr_ranking", number)
            if rank_path.exists():
                ranking_payload = json.loads(rank_path.read_text())
                if ranking_payload["run_key"] != rank_key:
                    raise ValueError(f"Stale mRMR ranking cache: {rank_path}")
                ranking = ranking_payload["ranking"]
            else:
                selector = DiscretizedMRMR(120, 10)
                started = time.perf_counter()
                selector.fit(matrix[tr], y[tr], feature_names)
                selection_seconds = time.perf_counter() - started
                ranking = selector.scores_
                _json(rank_path, {"run_key": rank_key, "fold": number, "selection_seconds": selection_seconds, "training_subjects": fold["train_subjects"], "ranking": ranking})
            ranked_indices = np.asarray([row["index"] for row in ranking], dtype=np.int64)
            default_params = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"}
            primary_cached = None
            primary_summary = _paths(stage, number)[0]
            if primary_summary.exists():
                old_payload = json.loads(primary_summary.read_text())
                cached_k = int(old_payload["selected_k"])
                cached_key = _run_key(config, stage, number, {"k": cached_k, "parameters": default_params})
                primary_cached = _cached(stage, number, cached_key)
            if primary_cached is not None:
                rows = primary_cached["feature_count_validation_curve"]
                best_row = select_feature_count(rows)
                if best_row["k"] != int(primary_cached["selected_k"]):
                    raise ValueError(f"Cached D6 feature count does not match its validation curve for fold {number}")
            else:
                rows = []
                for k in FEATURE_COUNTS:
                    model, training_seconds = _fit_rf(matrix[tr][:, ranked_indices[:k]], y[tr], default_params)
                    val_prob = model.predict_proba(matrix[vi][:, ranked_indices[:k]])[:, 1]
                    rows.append({"k": k, "validation_f1": _threshold_metrics(y[vi], val_prob, .5)["f1"], "training_seconds": training_seconds})
                best_row = select_feature_count(rows)
            chosen_k = best_row["k"]
            chosen = ranked_indices[:chosen_k]
            stage_variants = [(stage, chosen, default_params, "mRMR_optimum_k"), ("D6_D5param_plus_mRMR", chosen, None, "D5_optimal_parameters")]
            # D5's hyperparameters are reused only after they were selected on this fold's validation set.
            d5_path, _, _, _ = _paths("D5_rf_optimization", number)
            d5_summary = json.loads(d5_path.read_text()) if d5_path.exists() else None
            if d5_summary is None:
                stage_variants = stage_variants[:1]
            else:
                stage_variants[1] = (stage_variants[1][0], chosen, d5_summary["selected_parameters"], stage_variants[1][3])
            for stage_name, selected, params_override, label in stage_variants:
                params = params_override or {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"}
                run_key = _run_key(config, stage_name, number, {"k": chosen_k, "parameters": params})
                cached = _cached(stage_name, number, run_key)
                if cached:
                    payloads.append(cached)
                    continue
                model, train_seconds = _fit_rf(matrix[tr][:, selected], y[tr], params)
                val_prob = model.predict_proba(matrix[vi][:, selected])[:, 1]
                test_prob = model.predict_proba(matrix[ti][:, selected])[:, 1]
                threshold, curve = select_threshold(y[vi], val_prob)
                payload = {"run_key": run_key, "experiment": label, "model": stage_name, "fold": number, "selected_k": chosen_k, "selected_features": [feature_names[i] for i in selected], "selected_parameters": params, "feature_count_validation_curve": rows, "validation_threshold": threshold, "validation_f1": best_row["validation_f1"], "validation_threshold_curve": curve, "fixed_050_test": _threshold_metrics(y[ti], test_prob, .5), "optimized_test": _threshold_metrics(y[ti], test_prob, threshold), "training_seconds": train_seconds, "model_bytes": None, "selection_seconds": json.loads(rank_path.read_text())["selection_seconds"]}
                model_path = _paths(stage_name, number)[3]
                model_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump({"model": model, "features": payload["selected_features"], "feature_indices": selected.tolist()}, model_path)
                payload["model_bytes"] = model_path.stat().st_size
                _save_fold(stage_name, number, payload, _frame(metadata, vi, number, "validation", val_prob, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_prob, optimized_threshold=threshold), model_path)
                payloads.append(payload)
                print(f"{stage_name} fold {number}: k={chosen_k}, optimized F1={payload['optimized_test']['f1']:.3f}", flush=True)
        else:
            params_candidates = config["D5_rf_candidates"]
            run_key = _run_key(config, stage, number, params_candidates)
            cached = _cached(stage, number, run_key)
            if cached:
                payloads.append(cached)
                continue
            candidate_results = []
            for candidate_id, params in enumerate(params_candidates):
                model, seconds = _fit_rf(matrix[tr], y[tr], params)
                val_prob = model.predict_proba(matrix[vi])[:, 1]
                candidate_results.append({"candidate_id": candidate_id, "parameters": params, "validation": _threshold_metrics(y[vi], val_prob, .5), "training_seconds": seconds})
            best = max(candidate_results, key=lambda row: (row["validation"]["f1"], -row["candidate_id"]))
            selected_params = best["parameters"]
            model, training_seconds = _fit_rf(matrix[tr], y[tr], selected_params)
            val_prob = model.predict_proba(matrix[vi])[:, 1]
            test_prob = model.predict_proba(matrix[ti])[:, 1]
            threshold, curve = select_threshold(y[vi], val_prob)
            payload = {"run_key": run_key, "experiment": "D5_random_forest_optimization", "model": stage, "fold": number, "candidate_results": candidate_results, "selected_parameters": selected_params, "selected_validation_f1_at_050": best["validation"]["f1"], "validation_threshold": threshold, "validation_threshold_curve": curve, "fixed_050_test": _threshold_metrics(y[ti], test_prob, .5), "optimized_test": _threshold_metrics(y[ti], test_prob, threshold), "training_seconds": training_seconds, "model_bytes": None, "feature_count": matrix.shape[1]}
            model_path = _paths(stage, number)[3]
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "features": feature_names}, model_path)
            payload["model_bytes"] = model_path.stat().st_size
            _save_fold(stage, number, payload, _frame(metadata, vi, number, "validation", val_prob, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_prob, optimized_threshold=threshold), model_path)
            payloads.append(payload)
            print(f"D5 fold {number}: {selected_params} | optimized test F1={payload['optimized_test']['f1']:.3f}", flush=True)
    return payloads


def run_d5_rf_optimization(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return _run_rf_selection_stage("D5_rf_optimization", "params", config or initialize_advanced())


def run_d6_feature_count(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    _save_stage_config("D6_feature_count", {"method": "discretized quantile mutual-information mRMR-MID", "n_bins": 10, "ranking_limit": 120, "feature_count_candidates": FEATURE_COUNTS, "selection_metric": "validation F1 at threshold 0.50", "tie_break": "smaller feature count", "reference": "248-feature D1 RF is plotted but excluded from mRMR selection", "random_seed": 42})
    payloads = _run_rf_selection_stage("D6_feature_count", "count", config)
    _plot_d6(payloads)
    return payloads


def write_sensor_coverage_analysis(channels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate usable raw windows per sensor set without changing the main 8,988-window comparison."""
    from fog_detection.eda import load_sensor_data
    from fog_detection.preprocessing import _fill_short_gaps, _split_at_time_gaps

    raw = load_sensor_data(ROOT / "data/raw/sensor_data.csv")
    summary = json.loads((ROOT / "data/processed/preprocessing_summary.json").read_text())
    processing = summary["config"]
    padlen = int(summary["filter"]["sos_padlen"])
    main_window_count = int(np.load(ROOT / "data/processed/windows.npz", allow_pickle=False)["windows"].shape[0])
    total_rows = len(raw)
    channel_rows = []
    for channel in channels:
        valid_count = int(np.isfinite(pd.to_numeric(raw[channel], errors="coerce").to_numpy(dtype=np.float64)).sum())
        channel_rows.append({"channel": channel, "valid_raw_samples": valid_count, "total_raw_samples": total_rows, "availability_fraction": valid_count / total_rows if total_rows else None})

    coverage_rows = []
    for name, keep in SENSOR_CONFIGS.items():
        selected_channels = [channel for channel in channels if keep(channel)]
        strict_complete_rows = 0
        potential_windows = 0
        for _, group in raw.groupby(["subjectID", "sessionID", "taskID"], sort=True, dropna=False):
            group = group.sort_values("timestamp", kind="stable").reset_index(drop=True)
            times = group.timestamp.to_numpy(dtype=np.float64)
            labels = pd.to_numeric(group.fog, errors="coerce").to_numpy(dtype=np.float64)
            values = group[selected_channels].to_numpy(dtype=np.float64, copy=True)
            strict_complete_rows += int(np.isfinite(values).all(axis=1).sum())
            time_segments = _split_at_time_gaps(times, 1.0 / float(processing["fs_hz"]))
            for start, end in time_segments:
                for channel_index in range(values.shape[1]):
                    values[start:end, channel_index], _ = _fill_short_gaps(values[start:end, channel_index], int(processing["max_interpolation_gap"]))
                valid = np.isfinite(values[start:end]).all(axis=1) & np.isfinite(times[start:end]) & np.isfinite(labels[start:end])
                edges = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(np.int8)))
                for local_start, local_end in zip(edges[::2], edges[1::2]):
                    run_length = int(local_end - local_start)
                    if run_length <= padlen:
                        continue
                    if run_length >= int(processing["window_size"]):
                        potential_windows += 1 + (run_length - int(processing["window_size"])) // int(processing["stride"])
        selected_channel_coverage = [row["availability_fraction"] for row in channel_rows if row["channel"] in selected_channels]
        coverage_rows.append({
            "sensor_configuration": name,
            "channel_count": len(selected_channels),
            "channels": ",".join(selected_channels),
            "mean_channel_raw_availability": float(np.mean(selected_channel_coverage)),
            "strict_complete_raw_row_fraction": strict_complete_rows / total_rows if total_rows else None,
            "strict_complete_raw_rows": strict_complete_rows,
            "potential_window_count_after_short_gap_fill": potential_windows,
            "main_comparison_window_count": main_window_count,
            "coverage_only_not_used_for_model_comparison": True,
        })
    coverage = pd.DataFrame(coverage_rows)
    if not coverage.empty:
        baseline_count = int(coverage.iloc[0]["potential_window_count_after_short_gap_fill"])
        coverage["potential_window_delta_vs_all_24"] = coverage["potential_window_count_after_short_gap_fill"] - baseline_count
    result_dir = ROOT / "artifacts/results/advanced/D12_sensor_coverage"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(channel_rows).to_csv(result_dir / "channel_availability.csv", index=False)
    coverage.to_csv(result_dir / "configuration_coverage.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(11, 5))
    positions = np.arange(len(coverage))
    axis.bar(positions, coverage.potential_window_count_after_short_gap_fill, color="#4472C4", label="Potential complete windows")
    axis.set_ylabel("Potential windows after short-gap handling")
    axis.set_xticks(positions, coverage.sensor_configuration, rotation=50, ha="right")
    availability_axis = axis.twinx()
    availability_axis.plot(positions, coverage.mean_channel_raw_availability * 100, color="#ED7D31", marker="o", label="Mean channel availability")
    availability_axis.set_ylabel("Mean raw channel availability (%)")
    axis.set_title("D12 sensor coverage only (model comparison still uses the same 8,988 windows)")
    handles_a, labels_a = axis.get_legend_handles_labels()
    handles_b, labels_b = availability_axis.get_legend_handles_labels()
    axis.legend(handles_a + handles_b, labels_a + labels_b, loc="best")
    figure.tight_layout()
    figure.savefig(ROOT / "artifacts/figures/advanced/D12_sensor_coverage.png", dpi=300)
    plt.close(figure)
    return pd.DataFrame(channel_rows), coverage


def run_d12_sensor_ablation(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    windows, _, metadata, channels, _, folds = _load_inputs()
    _save_stage_config("D12_sensor_ablation", {"sensor_channels": {name: [channel for channel in channels if predicate(channel)] for name, predicate in SENSOR_CONFIGS.items()}, "main_window_count": len(metadata), "same_window_ids_for_all_models": True, "models": ["RF", "CNN"], "rf_parameters": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"}, "cnn_parameters": {"dropout": .3, "learning_rate": .001, "weight_decay": .0001, "batch_size": 64, "loss": "training-weighted BCE", "max_epochs": 30, "patience": 5}, "coverage_only_method": "recount preprocessing-eligible windows per sensor set; never used as model evaluation data"})
    write_sensor_coverage_analysis(channels)
    y = metadata.label.to_numpy(np.int64)
    output = []
    for sensor_name, keep in SENSOR_CONFIGS.items():
        selected_channels = [i for i, channel in enumerate(channels) if keep(channel)]
        if not selected_channels:
            raise ValueError(f"No channels for sensor config {sensor_name}")
        sensor_windows = windows[:, selected_channels, :]
        matrix, feature_names = extract_features(sensor_windows, [channels[i] for i in selected_channels])
        for model_type in ("RF", "CNN"):
            stage = f"D12_sensor_ablation/{sensor_name}/{model_type}"
            for fold in folds:
                number = fold["fold"]
                tr, vi, ti = (np.asarray(fold[key], dtype=np.int64) for key in ("train_indices", "validation_indices", "test_indices"))
                details = {"sensor": sensor_name, "channels": [channels[i] for i in selected_channels], "model_type": model_type}
                key = _run_key(config, stage, number, details)
                cached = _cached(stage, number, key)
                if cached:
                    output.append(cached)
                    continue
                if model_type == "RF":
                    model, training_seconds = _fit_rf(matrix[tr], y[tr], {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced"})
                    val_prob = model.predict_proba(matrix[vi])[:, 1]
                    test_prob = model.predict_proba(matrix[ti])[:, 1]
                    model_path = _paths(stage, number)[3]
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump({"model": model, "features": feature_names}, model_path)
                    model_bytes = model_path.stat().st_size
                    parameter_count = None
                    inference_seconds = None
                else:
                    model_path = _paths(stage, number)[3].with_suffix(".pt")
                    model, details_cnn, val_prob, training_seconds, device, batch_size = _fit_cnn_experiment(sensor_windows, y, tr, vi, model_path, dropout=.3, lr=.001, weight_decay=.0001, batch_size=64, loss_kind="weighted_bce", max_epochs=30, patience=5, seed=42)
                    test_prob, inference_seconds = predict_cnn(model, sensor_windows, ti, model_path, batch_size)
                    model_bytes = model_path.stat().st_size
                    parameter_count = details_cnn["parameter_count"]
                threshold, curve = select_threshold(y[vi], val_prob)
                payload = {"run_key": key, "experiment": "D12_sensor_ablation", "model": stage, "fold": number, "sensor_configuration": sensor_name, "channel_count": len(selected_channels), "channels": details["channels"], "same_window_ids": True, "validation_threshold": threshold, "validation_threshold_curve": curve, "fixed_050_test": _threshold_metrics(y[ti], test_prob, .5), "optimized_test": _threshold_metrics(y[ti], test_prob, threshold), "training_seconds": training_seconds, "inference_seconds": inference_seconds, "model_bytes": model_bytes, "parameter_count": parameter_count}
                _save_fold(stage, number, payload, _frame(metadata, vi, number, "validation", val_prob, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_prob, optimized_threshold=threshold), model_path)
                output.append(payload)
                print(f"D12 {sensor_name} {model_type} fold {number}: test F1={payload['optimized_test']['f1']:.3f}", flush=True)
    _plot_d12(output)
    return output


def _load_baseline_cnn(windows: np.ndarray, fold: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    number = fold["fold"]
    vi, ti = np.asarray(fold["validation_indices"]), np.asarray(fold["test_indices"])
    path = ROOT / "artifacts/models" / f"D3_1D_CNN_fold{number}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = FoGCNN(int(checkpoint["channels"]))
    model.load_state_dict(checkpoint["state_dict"])
    val_prob, val_seconds = predict_cnn(model, windows, vi, path)
    test_prob, test_seconds = predict_cnn(model, windows, ti, path)
    return val_prob, test_prob, val_seconds + test_seconds


def run_d7_cnn_optimization(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    windows, _, metadata, _, _, folds = _load_inputs()
    y = metadata.label.to_numpy(np.int64)
    payloads = []
    candidates = config["D7_cnn_candidates"]
    for fold in folds:
        number = fold["fold"]
        tr, vi, ti = (np.asarray(fold[key], dtype=np.int64) for key in ("train_indices", "validation_indices", "test_indices"))
        stage = "D7_cnn_optimization"
        key = _run_key(config, stage, number, candidates)
        cached = _cached(stage, number, key)
        if cached:
            payloads.append(cached); continue
        rows = []
        selected = None
        selected_model = None
        selected_path = None
        selected_val_prob = None
        for candidate_id, candidate in enumerate(candidates):
            if candidate.get("baseline"):
                val_prob, _, inference_seconds = _load_baseline_cnn(windows, fold)
                baseline_json = json.loads((ROOT / f"artifacts/results/folds/D3_1D_CNN_fold{number}.json").read_text())
                row = {"candidate_id": candidate_id, "parameters": candidate, "validation_f1_at_050": _threshold_metrics(y[vi], val_prob, .5)["f1"], "training_seconds": baseline_json["training_seconds"], "inference_seconds": inference_seconds, "model_bytes": baseline_json["model_bytes"], "checkpoint": str(ROOT / "artifacts/models" / f"D3_1D_CNN_fold{number}.pt")}
                model_path = ROOT / "artifacts/models" / f"D3_1D_CNN_fold{number}.pt"
                model = FoGCNN(int(windows.shape[1])); checkpoint = torch.load(model_path, map_location="cpu", weights_only=False); model.load_state_dict(checkpoint["state_dict"])
            else:
                model_path = ROOT / "artifacts/models/advanced/D7_cnn_optimization" / f"fold_{number}_candidate_{candidate_id}.pt"
                model, details, val_prob, training_seconds, _, _ = _fit_cnn_experiment(windows, y, tr, vi, model_path, dropout=candidate["dropout"], lr=candidate["learning_rate"], weight_decay=candidate["weight_decay"], batch_size=candidate["batch_size"], loss_kind="weighted_bce", max_epochs=40, patience=8, seed=42)
                row = {"candidate_id": candidate_id, "parameters": candidate, "validation_f1_at_050": _threshold_metrics(y[vi], val_prob, .5)["f1"], "training_seconds": training_seconds, "inference_seconds": None, "model_bytes": model_path.stat().st_size, "checkpoint": str(model_path), "training_details": details}
            rows.append(row)
            if selected is None or (row["validation_f1_at_050"], -candidate_id) > (selected["validation_f1_at_050"], -selected["candidate_id"]):
                selected, selected_model, selected_path, selected_val_prob = row, model, model_path, val_prob
        assert selected is not None and selected_model is not None and selected_val_prob is not None
        # Reload the selected checkpoint with the matching dropout/architecture class.
        from fog_detection.models import AdvancedFoGCNN
        chosen = candidates[selected["candidate_id"]]
        checkpoint = torch.load(selected_path, map_location="cpu", weights_only=False)
        selected_model = AdvancedFoGCNN(int(checkpoint["channels"]), dropout=float(chosen.get("dropout", .3)), multiscale=False)
        selected_model.load_state_dict(checkpoint["state_dict"])
        test_prob, inference_seconds = predict_cnn(selected_model, windows, ti, selected_path, int(chosen.get("batch_size", 64)))
        threshold, curve = select_threshold(y[vi], selected_val_prob)
        payload = {"run_key": key, "experiment": "D7_1D_CNN_optimization", "model": stage, "fold": number, "candidates": rows, "selected_candidate": selected, "validation_threshold": threshold, "validation_threshold_curve": curve, "fixed_050_test": _threshold_metrics(y[ti], test_prob, .5), "optimized_test": _threshold_metrics(y[ti], test_prob, threshold), "training_seconds": selected["training_seconds"], "inference_seconds": inference_seconds, "model_bytes": selected["model_bytes"], "parameter_count": sum(parameter.numel() for parameter in selected_model.parameters())}
        # Preserve a clear pointer to the chosen candidate instead of touching baseline checkpoints.
        model_path = _paths(stage, number)[3].with_suffix(".pt")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        if selected_path != model_path:
            import shutil
            shutil.copy2(selected_path, model_path)
        _save_fold(stage, number, payload, _frame(metadata, vi, number, "validation", selected_val_prob, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_prob, optimized_threshold=threshold), model_path)
        payloads.append(payload)
        print(f"D7 fold {number}: candidate {selected['candidate_id']} validation F1={selected['validation_f1_at_050']:.3f}, test F1={payload['optimized_test']['f1']:.3f}", flush=True)
    _plot_stage_comparison(payloads, "D7_cnn_optimization", "optimized_test")
    return payloads


def run_d8_multiscale(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    windows, _, metadata, _, _, folds = _load_inputs()
    y = metadata.label.to_numpy(np.int64)
    payloads = []
    for fold in folds:
        number = fold["fold"]; tr, vi, ti = (np.asarray(fold[key], dtype=np.int64) for key in ("train_indices", "validation_indices", "test_indices"))
        stage = "D8_multiscale_cnn"; params = config["D8_multiscale"]; key = _run_key(config, stage, number, params)
        cached = _cached(stage, number, key)
        if cached: payloads.append(cached); continue
        model_path = _paths(stage, number)[3].with_suffix(".pt")
        model, details, val_prob, training_seconds, device, batch = _fit_cnn_experiment(windows, y, tr, vi, model_path, dropout=.3, lr=.001, weight_decay=.0001, batch_size=64, loss_kind="weighted_bce", max_epochs=30, patience=5, seed=42, architecture="multiscale")
        test_prob, inference_seconds = predict_cnn(model, windows, ti, model_path, batch)
        threshold, curve = select_threshold(y[vi], val_prob)
        baseline_json = json.loads((ROOT / f"artifacts/results/folds/D3_1D_CNN_fold{number}.json").read_text())
        payload = {"run_key": key, "experiment": "D8_multiscale_cnn", "model": stage, "fold": number, "architecture": params, "validation_threshold": threshold, "validation_threshold_curve": curve, "fixed_050_test": _threshold_metrics(y[ti], test_prob, .5), "optimized_test": _threshold_metrics(y[ti], test_prob, threshold), "baseline_D3_test_metrics": {key: baseline_json[key] for key in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "average_precision", "balanced_accuracy")}, "training_seconds": training_seconds, "inference_seconds": inference_seconds, "model_bytes": model_path.stat().st_size, "parameter_count": details["parameter_count"], "device": device, "training_details": details}
        _save_fold(stage, number, payload, _frame(metadata, vi, number, "validation", val_prob, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_prob, optimized_threshold=threshold), model_path)
        payloads.append(payload)
        print(f"D8 fold {number}: validation F1={details['best_validation_f1_at_050']:.3f}, test F1={payload['optimized_test']['f1']:.3f}", flush=True)
    _plot_stage_comparison(payloads, "D8_multiscale_cnn", "optimized_test")
    return payloads


def run_d9_focal_loss(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    windows, _, metadata, _, _, folds = _load_inputs(); y = metadata.label.to_numpy(np.int64)
    payloads = []
    losses = [("unweighted_bce", "bce"), ("weighted_bce", "weighted_bce"), ("focal_gamma_1", "focal:1"), ("focal_gamma_2", "focal:2")]
    for name, loss_kind in losses:
        for fold in folds:
            number = fold["fold"]; tr, vi, ti = (np.asarray(fold[key], dtype=np.int64) for key in ("train_indices", "validation_indices", "test_indices"))
            stage = f"D9_focal_loss/{name}"; key = _run_key(config, stage, number, {"loss": loss_kind, **config["D9_training"]})
            cached = _cached(stage, number, key)
            if cached: payloads.append(cached); continue
            model_path = _paths(stage, number)[3].with_suffix(".pt")
            model, details, val_prob, training_seconds, device, batch = _fit_cnn_experiment(windows, y, tr, vi, model_path, dropout=.3, lr=.001, weight_decay=.0001, batch_size=64, loss_kind=loss_kind, max_epochs=30, patience=5, seed=42)
            test_prob, inference_seconds = predict_cnn(model, windows, ti, model_path, batch)
            threshold, curve = select_threshold(y[vi], val_prob)
            payload = {"run_key": key, "experiment": "D9_loss_comparison", "model": stage, "fold": number, "loss": loss_kind, "alpha": None, "pos_weight": details["pos_weight"], "validation_threshold": threshold, "validation_threshold_curve": curve, "fixed_050_test": _threshold_metrics(y[ti], test_prob, .5), "optimized_test": _threshold_metrics(y[ti], test_prob, threshold), "training_seconds": training_seconds, "inference_seconds": inference_seconds, "model_bytes": model_path.stat().st_size, "parameter_count": details["parameter_count"], "device": device, "training_details": details}
            _save_fold(stage, number, payload, _frame(metadata, vi, number, "validation", val_prob, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_prob, optimized_threshold=threshold), model_path)
            payloads.append(payload)
            print(f"D9 {name} fold {number}: test F1={payload['optimized_test']['f1']:.3f}", flush=True)
    _plot_stage_comparison(payloads, "D9_focal_loss", "optimized_test")
    return payloads


def _save_environment_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "scikit-learn", "scipy", "torch", "xgboost-cpu")
    versions = {"python": sys.version.split()[0]}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    import xgboost
    versions["xgboost_module"] = xgboost.__version__
    path = ROOT / "artifacts/results/advanced/environment_versions.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != versions:
            raise ValueError("Advanced run environment changed; preserve outputs and use a new run directory")
    else:
        _json(path, versions)
    return versions


def training_scale_pos_weight(training_labels: np.ndarray) -> float:
    """Compute XGBoost class balance from the supplied training labels only."""
    labels = np.asarray(training_labels, dtype=np.int64)
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError("training_labels must be a one-dimensional binary array")
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    return negatives / max(positives, 1)


def run_d10_xgboost(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Search a fixed XGBoost candidate list on validation, then score each test fold once."""
    config = config or initialize_advanced()
    _save_environment_versions()
    _save_stage_config("D10_xgboost", {"candidates": config["D10_xgboost_candidates"], "maximum_distinct_candidate_configurations_per_fold": 8, "same_candidate_list_applied_to_each_feature_variant": True, "objective": "binary:logistic", "tree_method": "hist", "class_balance": "scale_pos_weight computed from training labels only", "model_selection": "validation F1 at threshold 0.50", "threshold_selection": "validation F1", "variants": ["all 248 features", "D6 validation-selected mRMR feature count"], "seed": 42})
    from xgboost import XGBClassifier

    _, matrix, metadata, _, feature_names, folds = _load_inputs()
    y = metadata.label.to_numpy(np.int64)
    outputs = []
    candidates = config["D10_xgboost_candidates"]
    for variant in ("all_features", "mrmr_optimum_k"):
        for fold in folds:
            number = fold["fold"]
            tr, vi, ti = (np.asarray(fold[key], dtype=np.int64) for key in ("train_indices", "validation_indices", "test_indices"))
            if variant == "all_features":
                selected = np.arange(matrix.shape[1], dtype=np.int64)
            else:
                d6_path = _paths("D6_feature_count", number)[0]
                if not d6_path.exists():
                    raise FileNotFoundError(f"D6 optimum is required before D10: {d6_path}")
                d6_payload = json.loads(d6_path.read_text())
                selected_names = d6_payload["selected_features"]
                selected = np.asarray([feature_names.index(name) for name in selected_names], dtype=np.int64)
            stage = f"D10_xgboost/{variant}"
            details = {"variant": variant, "feature_names": [feature_names[i] for i in selected], "candidates": candidates}
            run_key = _run_key(config, stage, number, details)
            cached = _cached(stage, number, run_key)
            if cached:
                outputs.append(cached)
                continue
            x = matrix[:, selected]
            scale_pos_weight = training_scale_pos_weight(y[tr])
            candidate_results = []
            best_model = None
            best_row = None
            search_seconds = 0.0
            for candidate_id, parameters in enumerate(candidates):
                model = XGBClassifier(
                    **parameters,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    scale_pos_weight=scale_pos_weight,
                    random_state=42,
                    n_jobs=4,
                    verbosity=0,
                )
                started = time.perf_counter()
                model.fit(x[tr], y[tr])
                training_seconds = time.perf_counter() - started
                search_seconds += training_seconds
                val_probability = model.predict_proba(x[vi])[:, 1]
                validation_f1 = _threshold_metrics(y[vi], val_probability, .5)["f1"]
                row = {"candidate_id": candidate_id, "parameters": parameters, "validation_f1_at_050": validation_f1, "training_seconds": training_seconds}
                candidate_results.append(row)
                if best_row is None or (validation_f1, -candidate_id) > (best_row["validation_f1_at_050"], -best_row["candidate_id"]):
                    best_row, best_model = row, model
            assert best_model is not None and best_row is not None
            inference_started = time.perf_counter()
            val_probability = best_model.predict_proba(x[vi])[:, 1]
            test_probability = best_model.predict_proba(x[ti])[:, 1]
            inference_seconds = time.perf_counter() - inference_started
            threshold, curve = select_threshold(y[vi], val_probability)
            payload = {
                "run_key": run_key, "experiment": "D10_XGBoost", "model": stage, "fold": number,
                "feature_count": len(selected), "selected_features": [feature_names[i] for i in selected],
                "candidate_results": candidate_results, "selected_candidate": best_row,
                "objective": "binary:logistic", "tree_method": "hist", "scale_pos_weight": scale_pos_weight,
                "validation_threshold": threshold, "validation_threshold_curve": curve,
                "fixed_050_test": _threshold_metrics(y[ti], test_probability, .5),
                "optimized_test": _threshold_metrics(y[ti], test_probability, threshold),
                "training_seconds": best_row["training_seconds"], "search_training_seconds": search_seconds,
                "inference_seconds": inference_seconds, "model_bytes": None,
            }
            model_path = _paths(stage, number)[3]
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": best_model, "features": payload["selected_features"], "feature_indices": selected.tolist()}, model_path)
            payload["model_bytes"] = model_path.stat().st_size
            _save_fold(stage, number, payload, _frame(metadata, vi, number, "validation", val_probability, optimized_threshold=threshold), _frame(metadata, ti, number, "test", test_probability, optimized_threshold=threshold), model_path)
            outputs.append(payload)
            print(f"D10 {variant} fold {number}: candidate {best_row['candidate_id']}, test F1={payload['optimized_test']['f1']:.3f}", flush=True)
    _plot_stage_comparison(outputs, "D10_xgboost", "optimized_test")
    return outputs


def ensemble_weight_candidates(model_count: int, step: float = .25) -> list[tuple[float, ...]]:
    """Return a deterministic simplex grid with strictly positive weights."""
    units = round(1 / step)
    if model_count < 2 or units < model_count or abs(units * step - 1.0) > 1e-9:
        raise ValueError("step must divide 1 and allow a positive weight for every model")
    candidates = [weights for weights in itertools.product(range(1, units + 1), repeat=model_count) if sum(weights) == units]
    return [tuple(value / units for value in weights) for weights in candidates]


def select_ensemble(validation_labels: np.ndarray, validation_probabilities: np.ndarray, model_names: list[str], step: float = .25) -> tuple[tuple[float, ...], float, list[dict[str, Any]]]:
    """Select positive simplex weights and a threshold using validation labels only."""
    labels = np.asarray(validation_labels, dtype=np.int64)
    probabilities = np.asarray(validation_probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape != (len(labels), len(model_names)) or not np.isfinite(probabilities).all():
        raise ValueError("ensemble probabilities must be finite and aligned with validation labels and model names")
    searches = []
    for weights in ensemble_weight_candidates(len(model_names), step):
        combined = probabilities @ np.asarray(weights)
        threshold, curve = select_threshold(labels, combined)
        row = {"weights": dict(zip(model_names, weights)), "threshold": threshold, "validation_f1": max(item["f1"] for item in curve)}
        searches.append(row)
    # Deterministic tie break: higher F1, then higher threshold, then lexicographically higher weights.
    best = max(searches, key=lambda row: (row["validation_f1"], row["threshold"], tuple(row["weights"].values())))
    return tuple(best["weights"][name] for name in model_names), float(best["threshold"]), searches


def _aligned_model_frames(stage: str, fold: int, role: str, expected_ids: np.ndarray) -> dict[str, pd.DataFrame]:
    sources = {
        "RF": "D5_rf_optimization",
        "CNN": "D7_cnn_optimization",
        "XGBoost": "D10_xgboost/all_features",
    }
    frames = {}
    for name, source in sources.items():
        path = _paths(source, fold)[1 if role == "validation" else 2]
        if not path.exists():
            raise FileNotFoundError(f"{stage} requires completed predictions: {path}")
        frame = pd.read_csv(path).sort_values("window_id", kind="stable").reset_index(drop=True)
        if frame.window_id.duplicated().any() or not np.array_equal(frame.window_id.to_numpy(), np.sort(expected_ids)):
            raise ValueError(f"{stage} fold {fold} {role}: window IDs are not identical and unique for {name}")
        frames[name] = frame
    reference = frames["RF"]
    for name, frame in frames.items():
        if not np.array_equal(reference.window_id.to_numpy(), frame.window_id.to_numpy()) or not np.array_equal(reference.true_label.to_numpy(), frame.true_label.to_numpy()):
            raise ValueError(f"{stage} fold {fold} {role}: label/window alignment differs for {name}")
    return frames


def run_d11_ensemble(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    strategies = (("RF_CNN", ["RF", "CNN"]), ("RF_XGBoost_CNN", ["RF", "XGBoost", "CNN"]))
    ensemble_config = {
        "schema_version": 1,
        "selection_split": "validation only",
        "validation_thresholds": THRESHOLDS,
        "weight_step": config["D11_ensemble_weight_grid"]["step"],
        "weight_candidates": {name: [list(weights) for weights in ensemble_weight_candidates(len(models), config["D11_ensemble_weight_grid"]["step"])] for name, models in strategies},
        "model_order": {name: models for name, models in strategies},
        "weight_constraints": "strictly positive weights, sum to one",
        "tie_break": "higher validation F1, then higher threshold, then lexicographically higher weight vector",
        "seed": 42,
    }
    ensemble_config_path = ROOT / "artifacts/results/advanced/D11_ensemble/experiment_config.json"
    if ensemble_config_path.exists():
        if json.loads(ensemble_config_path.read_text()) != ensemble_config:
            raise ValueError("Existing D11 configuration differs; preserve outputs and use a new run directory")
    else:
        _json(ensemble_config_path, ensemble_config)
    _, _, metadata, _, _, folds = _load_inputs()
    outputs = []
    for fold in folds:
        number = fold["fold"]
        vi, ti = (np.asarray(fold[key], dtype=np.int64) for key in ("validation_indices", "test_indices"))
        val_frames = _aligned_model_frames("D11", number, "validation", metadata.iloc[vi].window_id.to_numpy())
        test_frames = _aligned_model_frames("D11", number, "test", metadata.iloc[ti].window_id.to_numpy())
        for strategy, names in strategies:
            stage = f"D11_ensemble/{strategy}"
            key = _run_key(config, stage, number, {"models": names, "weight_step": .25, "tie_break": "F1, higher threshold, lexicographically higher weights"})
            cached = _cached(stage, number, key)
            if cached:
                outputs.append(cached)
                continue
            val_probability_matrix = np.column_stack([val_frames[name].probability.to_numpy() for name in names])
            y_val = val_frames[names[0]].true_label.to_numpy(np.int64)
            weights, threshold, search = select_ensemble(y_val, val_probability_matrix, names, step=.25)
            test_probability_matrix = np.column_stack([test_frames[name].probability.to_numpy() for name in names])
            test_probability = test_probability_matrix @ np.asarray(weights)
            y_test = test_frames[names[0]].true_label.to_numpy(np.int64)
            fixed_metrics = _threshold_metrics(y_test, test_probability, .5)
            optimized_metrics = _threshold_metrics(y_test, test_probability, threshold)
            val_probability = val_probability_matrix @ np.asarray(weights)
            payload = {
                "run_key": key, "experiment": "D11_validation_weighted_soft_voting", "model": stage, "fold": number,
                "model_names": names, "selected_weights": dict(zip(names, weights)), "weight_candidates": search,
                "validation_threshold": threshold, "weight_constraints": "strictly positive weights summing to 1",
                "calibration_limitation": "component model probabilities may have different calibration",
                "fixed_050_test": fixed_metrics, "optimized_test": optimized_metrics,
                "test_window_ids_unique": test_frames[names[0]].window_id.is_unique,
            }
            val_frame = val_frames[names[0]][["window_id", "subject_id", "session_id", "task_id", "segment_id", "start_timestamp", "end_timestamp", "true_label"]].copy()
            test_frame = test_frames[names[0]][["window_id", "subject_id", "session_id", "task_id", "segment_id", "start_timestamp", "end_timestamp", "true_label"]].copy()
            for frame, probability in ((val_frame, val_probability), (test_frame, test_probability)):
                frame["probability"] = probability
                frame["pred_fixed_050"] = (probability >= .5).astype(np.int64)
                frame["pred_optimized"] = (probability >= threshold).astype(np.int64)
            model_path = _paths(stage, number)[3]
            _save_fold(stage, number, payload, val_frame, test_frame, model_path.with_suffix(".json"))
            _json(model_path.with_suffix(".json"), {"model_names": names, "weights": payload["selected_weights"], "threshold": threshold})
            outputs.append(payload)
            print(f"D11 {strategy} fold {number}: weights={payload['selected_weights']}, test F1={optimized_metrics['f1']:.3f}", flush=True)
    _plot_stage_comparison(outputs, "D11_ensemble", "optimized_test")
    return outputs


def _plot_stage_comparison(payloads: list[dict[str, Any]], name: str, metric_key: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not payloads: return
    frame = pd.DataFrame([{"model": item["model"].split("/")[-1], "fold": item["fold"], "f1": item[metric_key]["f1"], "sensitivity": item[metric_key]["recall_sensitivity"], "specificity": item[metric_key]["specificity"]} for item in payloads])
    figure_path = ROOT / "artifacts/figures/advanced" / f"{name}_comparison.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, metric in zip(axes, ("f1", "sensitivity", "specificity")):
        frame.groupby("model")[metric].agg(["mean", "std"]).plot.bar(y="mean", yerr="std", ax=ax, legend=False)
        ax.set(title=metric.title(), ylabel=f"Test {metric}", xlabel="Model"); ax.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(figure_path, dpi=300); plt.close(fig)


TEMPORAL_METHODS = ("none", "mean3", "mean5", "median3", "two_consecutive")


def causal_temporal_predictions(frame: pd.DataFrame, method: str, threshold: float) -> np.ndarray:
    """Apply causal smoothing, resetting at every recording segment or time gap."""
    if method not in TEMPORAL_METHODS:
        raise ValueError(f"Unknown temporal method: {method}")
    required = {"subject_id", "session_id", "task_id", "segment_id", "start_timestamp", "probability"}
    if not required <= set(frame.columns):
        raise ValueError(f"Missing temporal columns: {sorted(required - set(frame.columns))}")
    result = np.zeros(len(frame), dtype=np.int64)
    work = frame.reset_index(drop=True)
    groups = ["subject_id", "session_id", "task_id", "segment_id"]
    for _, group in work.groupby(groups, sort=False, dropna=False):
        group = group.sort_values("start_timestamp", kind="stable")
        indices = group.index.to_numpy()
        starts = group["start_timestamp"].to_numpy(dtype=np.float64)
        probs = group["probability"].to_numpy(dtype=np.float64)
        cuts = np.flatnonzero(np.diff(starts) > 0.75) + 1
        bounds = [0, *cuts.tolist(), len(group)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            local = probs[a:b]
            if method in ("none", "mean3", "mean5"):
                width = {"none": 1, "mean3": 3, "mean5": 5}[method]
                smooth = np.asarray([local[max(0, j - width + 1):j + 1].mean() for j in range(len(local))])
                labels = smooth >= threshold
            else:
                base = local >= threshold
                labels = np.zeros(len(base), dtype=bool)
                if method == "median3":
                    for j in range(len(base)):
                        history = base[max(0, j - 2):j + 1]
                        positives = int(history.sum())
                        labels[j] = positives > len(history) / 2 or (positives == len(history) / 2 and bool(base[j]))
                else:
                    for j in range(1, len(base)):
                        labels[j] = bool(base[j] and base[j - 1])
            result[indices[a:b]] = labels.astype(np.int64)
    return result


def _best_temporal_parameters(validation: pd.DataFrame) -> tuple[str, float, float, list[dict[str, Any]]]:
    y = validation.true_label.to_numpy(dtype=np.int64)
    choices = []
    curves = []
    method_order = {name: index for index, name in enumerate(TEMPORAL_METHODS)}
    for method in TEMPORAL_METHODS:
        for threshold in THRESHOLDS:
            pred = causal_temporal_predictions(validation, method, threshold)
            score = float(f1_score(y, pred, zero_division=0))
            row = {"method": method, "threshold": threshold, "validation_f1": score}
            choices.append(row); curves.append(row)
    best = max(choices, key=lambda row: (row["validation_f1"], -method_order[row["method"]], row["threshold"]))
    return best["method"], best["threshold"], best["validation_f1"], curves


def run_d13_temporal(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or initialize_advanced()
    _save_stage_config("D13_temporal", {"methods": list(TEMPORAL_METHODS), "thresholds": THRESHOLDS, "selection_split": "validation only", "smoothing": "causal; current and previous windows only", "reset_groups": ["subject_id", "session_id", "task_id", "segment_id"], "reset_on_time_gap_seconds": .75, "tie_break": "validation F1, higher threshold, earlier method in configured list", "real_time_limitation": "raw sosfiltfilt preprocessing is non-causal"})
    _, _, metadata, _, _, folds = _load_inputs()
    y = metadata.label.to_numpy(np.int64)
    models = [
        ("D3_1D_CNN", "D4_threshold/D3_1D_CNN"),
        ("D5_RF_optimized", "D5_rf_optimization"),
    ]
    payloads = []
    for display_name, source_stage in models:
        for fold in folds:
            number = fold["fold"]; vi, ti = np.asarray(fold["validation_indices"]), np.asarray(fold["test_indices"])
            stage = f"D13_temporal/{display_name}"; key = _run_key(config, stage, number, TEMPORAL_METHODS)
            cached = _cached(stage, number, key)
            if cached: payloads.append(cached); continue
            _, val_path, test_path, _ = _paths(source_stage, number)
            val_raw, test_raw = pd.read_csv(val_path), pd.read_csv(test_path)
            method, threshold, val_f1, curve = _best_temporal_parameters(val_raw)
            val_pred = causal_temporal_predictions(val_raw, method, threshold)
            test_pred = causal_temporal_predictions(test_raw, method, threshold)
            test_metrics = binary_metrics(test_raw.true_label, test_pred, test_raw.probability)
            fixed_metrics = binary_metrics(test_raw.true_label, test_raw.pred_fixed_050, test_raw.probability)
            payload = {"run_key": key, "experiment": "D13_causal_temporal_postprocessing", "model": display_name, "fold": number, "selected_method": method, "selected_threshold": threshold, "validation_f1": val_f1, "validation_search": curve, "fixed_050_test_no_postprocessing": fixed_metrics, "selected_test": test_metrics, "raw_probability_auc_ap": binary_metrics(test_raw.true_label, test_raw.pred_fixed_050, test_raw.probability), "test_delta": {metric: (test_metrics[metric] - fixed_metrics[metric] if test_metrics[metric] is not None and fixed_metrics[metric] is not None else None) for metric in ("precision", "recall_sensitivity", "specificity", "f1", "accuracy")}, "causal": True, "segment_and_time_gap_reset": True, "filtering_delay_note": "window-level offline onset offsets are not real-time latency; signal preprocessing uses non-causal sosfiltfilt"}
            val_out, test_out = val_raw.copy(), test_raw.copy()
            val_out["postprocessed_pred"] = val_pred; test_out["postprocessed_pred"] = test_pred
            model_path = _paths(stage, number)[3]
            _save_fold(stage, number, payload, val_out, test_out, model_path)
            _json(model_path, {"source_stage": source_stage, "selected_method": method, "selected_threshold": threshold})
            payloads.append(payload)
            print(f"D13 {display_name} fold {number}: {method}@{threshold:.3f}, F1={test_metrics['f1']:.3f}", flush=True)
    _plot_stage_comparison([{"model": p["model"], "fold": p["fold"], "optimized_test": p["selected_test"]} for p in payloads], "D13_temporal", "optimized_test")
    return payloads


ACTIVITY_NAMES = {1: "Walking", 2: "Sit", 3: "Stand", 4: "Sit-to-Stand", 5: "Stand-to-Sit", 6: "Turn Right", 7: "Turn Left"}
SEVERITY_NAMES = {1: "Shuffling", 2: "Trembling", 3: "Akinesia"}
RECORDING_GROUPS = ("subject_id", "session_id", "task_id", "segment_id")


def extract_raw_events(raw: pd.DataFrame, target: int = 1, fs_hz: float = 60.0) -> list[dict[str, Any]]:
    """Extract contiguous label events without crossing recording time gaps."""
    expected_dt = 1.0 / fs_hz
    records = []
    for key, group in raw.groupby(["subjectID", "sessionID", "taskID"], sort=True, dropna=False):
        group = group.sort_values("timestamp", kind="stable").reset_index(drop=True)
        times = group.timestamp.to_numpy(dtype=np.float64)
        cuts = np.flatnonzero((np.diff(times) <= 0) | (np.diff(times) > expected_dt * 1.5)) + 1
        bounds = [0, *cuts.tolist(), len(group)]
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end <= start: continue
            segment = group.iloc[start:end]
            labels = pd.to_numeric(segment.fog, errors="coerce").to_numpy(dtype=np.float64)
            local_times = segment.timestamp.to_numpy(dtype=np.float64)
            # Match preprocessing segment IDs: subject-session-task-first-row-offset.
            segment_id = f"{int(key[0])}-{int(key[1])}-{int(key[2])}-{start}"
            valid_mask = labels == target
            starts = np.flatnonzero(valid_mask & ~np.r_[False, valid_mask[:-1]])
            ends = np.flatnonzero(valid_mask & ~np.r_[valid_mask[1:], False]) + 1
            for local_start, local_end in zip(starts, ends):
                portion = segment.iloc[int(local_start):int(local_end)]
                activity_values = pd.to_numeric(portion.activity, errors="coerce").dropna()
                severity_values = pd.to_numeric(portion.fog_severity, errors="coerce").dropna()
                activity = int(activity_values.mode().iloc[0]) if len(activity_values) else None
                severity_counts = severity_values.value_counts()
                severity = int(severity_counts.index[0]) if len(severity_counts) else None
                event_start = float(local_times[local_start]); event_end = float(local_times[local_end - 1] + expected_dt)
                records.append({"subject_id": int(key[0]), "session_id": int(key[1]), "task_id": int(key[2]), "segment_id": segment_id, "start": event_start, "end": event_end, "duration_seconds": event_end - event_start, "activity_code": activity, "activity": ACTIVITY_NAMES.get(activity, "Unknown"), "severity_code": severity, "severity": SEVERITY_NAMES.get(severity, "Unknown"), "sample_count": int(local_end - local_start)})
    return records


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals: return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(float(start), float(end)) for start, end in merged]


def _interval_overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _raw_time_components(raw: pd.DataFrame, fs_hz: float = 60.0) -> dict[tuple[int, int, int], list[tuple[int, int, int]]]:
    """Map raw row offsets to continuous timestamp components for each record."""
    components: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    expected_dt = 1.0 / fs_hz
    for key, group in raw.groupby(["subjectID", "sessionID", "taskID"], sort=True, dropna=False):
        ordered = group.sort_values("timestamp", kind="stable").reset_index(drop=True)
        times = ordered.timestamp.to_numpy(dtype=np.float64)
        cuts = np.flatnonzero((np.diff(times) <= 0) | (np.diff(times) > expected_dt * 1.5)) + 1
        bounds = [0, *cuts.tolist(), len(ordered)]
        components[(int(key[0]), int(key[1]), int(key[2]))] = [(start, end, start) for start, end in zip(bounds[:-1], bounds[1:]) if end > start]
    return components


def _component_id_for_segment(subject: int, session: int, task: int, segment_id: str, components: dict[tuple[int, int, int], list[tuple[int, int, int]]]) -> str | None:
    try:
        offset = int(str(segment_id).rsplit("-", 1)[-1])
    except (TypeError, ValueError):
        return None
    for start, end, component_start in components.get((int(subject), int(session), int(task)), []):
        if start <= offset < end:
            return f"{subject}-{session}-{task}-{component_start}"
    return None


def _window_support(frame: pd.DataFrame, components: dict[tuple[int, int, int], list[tuple[int, int, int]]] | None = None) -> dict[tuple[int, int, int, str], list[tuple[float, float]]]:
    coverage: dict[tuple[int, int, int, str], list[tuple[float, float]]] = {}
    dt = 1 / 60
    for row in frame.itertuples(index=False):
        segment_id = str(row.segment_id)
        if components is not None:
            segment_id = _component_id_for_segment(row.subject_id, row.session_id, row.task_id, segment_id, components) or segment_id
        key = (int(row.subject_id), int(row.session_id), int(row.task_id), segment_id)
        coverage.setdefault(key, []).append((float(row.start_timestamp), float(row.end_timestamp) + dt))
    return {key: _merge_intervals(value) for key, value in coverage.items()}


def _predicted_events(frame: pd.DataFrame, label_column: str, components: dict[tuple[int, int, int], list[tuple[int, int, int]]] | None = None) -> list[dict[str, Any]]:
    events = []
    positive = frame.loc[frame[label_column].astype(int) == 1]
    for keys, group in positive.groupby(list(RECORDING_GROUPS), sort=True, dropna=False):
        group = group.sort_values("start_timestamp", kind="stable")
        intervals = _merge_intervals([(float(row.start_timestamp), float(row.end_timestamp) + 1 / 60) for row in group.itertuples(index=False)])
        segment_id = str(keys[3])
        if components is not None:
            segment_id = _component_id_for_segment(int(keys[0]), int(keys[1]), int(keys[2]), segment_id, components) or segment_id
        for start, end in intervals:
            events.append({"subject_id": int(keys[0]), "session_id": int(keys[1]), "task_id": int(keys[2]), "segment_id": segment_id, "start": start, "end": end, "duration_seconds": end - start, "activity": "Unknown", "severity": "Unknown"})
    return events


def match_events(ground_truth: list[dict[str, Any]], predictions: list[dict[str, Any]], minimum_gt_overlap: float = 0.5) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """One-to-one maximum-overlap matches within recording segments."""
    if not 0 <= minimum_gt_overlap <= 1: raise ValueError("minimum_gt_overlap must be in [0, 1]")
    matches = []; unmatched_gt = []; unmatched_pred = []
    keys = sorted(set((event["subject_id"], event["session_id"], event["task_id"], event["segment_id"]) for event in ground_truth + predictions))
    for key in keys:
        gt_ids = [i for i, event in enumerate(ground_truth) if (event["subject_id"], event["session_id"], event["task_id"], event["segment_id"]) == key]
        pred_ids = [i for i, event in enumerate(predictions) if (event["subject_id"], event["session_id"], event["task_id"], event["segment_id"]) == key]
        if not gt_ids or not pred_ids:
            unmatched_gt.extend(gt_ids); unmatched_pred.extend(pred_ids); continue
        scores = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for i, gt_index in enumerate(gt_ids):
            gt = ground_truth[gt_index]; duration = max(gt["end"] - gt["start"], 1e-12)
            for j, pred_index in enumerate(pred_ids):
                pred = predictions[pred_index]
                overlap = _interval_overlap((gt["start"], gt["end"]), (pred["start"], pred["end"]))
                fraction = overlap / duration
                if fraction + EVENT_OVERLAP_FRACTION_EPSILON >= minimum_gt_overlap: scores[i, j] = fraction
        rows, cols = linear_sum_assignment(scores, maximize=True)
        used_gt, used_pred = set(), set()
        for i, j in zip(rows, cols):
            if scores[i, j] > 0:
                matches.append((gt_ids[i], pred_ids[j], float(scores[i, j])))
                used_gt.add(gt_ids[i]); used_pred.add(pred_ids[j])
        unmatched_gt.extend(index for index in gt_ids if index not in used_gt)
        unmatched_pred.extend(index for index in pred_ids if index not in used_pred)
    return matches, unmatched_gt, unmatched_pred


def _coverage_fraction(event: dict[str, Any], coverage: dict[tuple[int, int, int, str], list[tuple[float, float]]]) -> float:
    key = (event["subject_id"], event["session_id"], event["task_id"], event["segment_id"])
    duration = max(event["end"] - event["start"], 1e-12)
    covered = sum(_interval_overlap((event["start"], event["end"]), interval) for interval in coverage.get(key, []))
    return min(1.0, covered / duration)


def _evaluate_event_predictions(raw: pd.DataFrame, all_windows: pd.DataFrame, predictions: pd.DataFrame, label_column: str, min_overlap: float = .5) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gt_all = extract_raw_events(raw, target=1)
    components = _raw_time_components(raw)
    gt_coverage = _window_support(all_windows, components)
    gt_rows = [{**event, "coverage_fraction": _coverage_fraction(event, gt_coverage)} for event in gt_all]
    evaluable = [event for event in gt_rows if event["coverage_fraction"] >= RAW_EVENT_MIN_COVERAGE]
    predicted = _predicted_events(predictions, label_column, components)
    # Attribute each predicted interval to the nearest official activity label in
    # the same recording key; activity is used only for error analysis.
    for event in predicted:
        rows = raw.loc[(raw.subjectID == event["subject_id"]) & (raw.sessionID == event["session_id"]) & (raw.taskID == event["task_id"])]
        if rows.empty: continue
        component_start = int(event["segment_id"].rsplit("-", 1)[-1])
        record_key = (event["subject_id"], event["session_id"], event["task_id"])
        component = next((item for item in components.get(record_key, []) if item[2] == component_start), None)
        if component is not None:
            ordered = rows.sort_values("timestamp", kind="stable").reset_index(drop=True)
            rows = ordered.iloc[component[0]:component[1]]
        if rows.empty: continue
        times = rows.timestamp.to_numpy(dtype=np.float64)
        nearest = int(np.argmin(np.abs(times - (event["start"] + event["end"]) / 2)))
        code = pd.to_numeric(rows.iloc[nearest].get("activity"), errors="coerce")
        event["activity_code"] = int(code) if pd.notna(code) and int(code) in ACTIVITY_NAMES else None
        event["activity"] = ACTIVITY_NAMES.get(event["activity_code"], "Unknown")
    matches, missed, unmatched_predictions = match_events(evaluable, predicted, min_overlap)
    unevaluable = [event for event in gt_rows if event["coverage_fraction"] < RAW_EVENT_MIN_COVERAGE]
    # Do not count a prediction as an alarm only when most of its duration
    # overlaps a raw FoG event that could not be evaluated due to sensor gaps.
    unscored_prediction_overlaps: dict[int, tuple[float, int]] = {}
    for pi in unmatched_predictions:
        pred = predicted[pi]
        key = (pred["subject_id"], pred["session_id"], pred["task_id"], pred["segment_id"])
        interval = (pred["start"], pred["end"])
        overlapping = [
            event for event in unevaluable
            if (event["subject_id"], event["session_id"], event["task_id"], event["segment_id"]) == key
            and _interval_overlap(interval, (event["start"], event["end"])) > 0
        ]
        overlap_intervals = _merge_intervals([
            (max(interval[0], event["start"]), min(interval[1], event["end"]))
            for event in overlapping
        ])
        overlap_seconds = sum(end - start for start, end in overlap_intervals)
        predicted_duration = max(interval[1] - interval[0], 1e-12)
        overlap_fraction = min(1.0, overlap_seconds / predicted_duration)
        if overlap_fraction + EVENT_OVERLAP_FRACTION_EPSILON >= UNSCORED_PREDICTION_OVERLAP_FRACTION:
            unscored_prediction_overlaps[pi] = (overlap_fraction, len(overlapping))
    unscored_predictions = set(unscored_prediction_overlaps)
    false_positive = [pi for pi in unmatched_predictions if pi not in unscored_predictions]
    true_positive = len(matches)
    precision = true_positive / (true_positive + len(false_positive)) if true_positive + len(false_positive) else None
    recall = true_positive / len(evaluable) if evaluable else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    # No-FoG hours are estimated from raw non-FoG sample intervals covered by evaluated windows.
    nofog_events = extract_raw_events(raw, target=0)
    negative_seconds = sum(_coverage_fraction(event, gt_coverage) * event["duration_seconds"] for event in nofog_events)
    hours = negative_seconds / 3600
    metrics = {"all_raw_fog_events": len(gt_all), "evaluable_fog_events": len(evaluable), "events_below_50pct_processed_coverage": len(gt_all) - len(evaluable), "mean_raw_event_coverage_fraction": float(np.mean([e["coverage_fraction"] for e in gt_rows])) if gt_rows else None, "minimum_gt_overlap_for_match": min_overlap, "unscored_prediction_overlap_fraction_threshold": UNSCORED_PREDICTION_OVERLAP_FRACTION, "matched_events": true_positive, "missed_events": len(missed), "false_positive_events": len(false_positive), "predictions_unscored_for_overlapping_low_coverage_fog": len(unscored_predictions), "event_precision": precision, "event_recall": recall, "event_f1": f1, "no_fog_evaluable_hours": hours, "false_positive_events_per_no_fog_hour": len(false_positive) / hours if hours > 0 else None, "offline_onset_difference_mean_seconds": float(np.mean([predicted[pi]["start"] - evaluable[gi]["start"] for gi, pi, _ in matches])) if true_positive else None}
    for event in gt_rows:
        event["evaluable"] = event["coverage_fraction"] >= RAW_EVENT_MIN_COVERAGE
    # Attach matched event attributes to output records for type/duration error analysis.
    detail = []
    for gi, pi, overlap in matches:
        gt, pred = evaluable[gi], predicted[pi]
        detail.append({"status": "matched", "subject_id": gt["subject_id"], "session_id": gt["session_id"], "task_id": gt["task_id"], "segment_id": gt["segment_id"], "gt_duration_seconds": gt["duration_seconds"], "prediction_duration_seconds": pred["duration_seconds"], "activity": gt["activity"], "activity_code": gt["activity_code"], "severity": gt["severity"], "severity_code": gt["severity_code"], "overlap_fraction_of_gt": overlap, "offline_onset_difference_seconds": pred["start"] - gt["start"]})
    for gi in missed:
        gt = evaluable[gi]
        detail.append({"status": "missed", "subject_id": gt["subject_id"], "session_id": gt["session_id"], "task_id": gt["task_id"], "segment_id": gt["segment_id"], "gt_duration_seconds": gt["duration_seconds"], "prediction_duration_seconds": None, "activity": gt["activity"], "activity_code": gt["activity_code"], "severity": gt["severity"], "severity_code": gt["severity_code"], "overlap_fraction_of_gt": 0., "offline_onset_difference_seconds": None})
    for pi in false_positive:
        pred = predicted[pi]
        detail.append({"status": "false_positive", "subject_id": pred["subject_id"], "session_id": pred["session_id"], "task_id": pred["task_id"], "segment_id": pred["segment_id"], "gt_duration_seconds": None, "prediction_duration_seconds": pred["duration_seconds"], "activity": pred.get("activity", "Unknown"), "activity_code": pred.get("activity_code"), "severity": "Unknown", "severity_code": None, "overlap_fraction_of_gt": None, "offline_onset_difference_seconds": None})
    for pi in sorted(unscored_predictions):
        pred = predicted[pi]
        overlap_fraction, overlap_count = unscored_prediction_overlaps[pi]
        detail.append({"status": "unscored_low_coverage_fog_overlap", "subject_id": pred["subject_id"], "session_id": pred["session_id"], "task_id": pred["task_id"], "segment_id": pred["segment_id"], "gt_duration_seconds": None, "prediction_duration_seconds": pred["duration_seconds"], "overlapping_unscored_gt_event_count": overlap_count, "overlap_fraction_of_prediction": overlap_fraction, "activity": pred.get("activity", "Unknown"), "activity_code": pred.get("activity_code"), "severity": "Unknown", "severity_code": None, "overlap_fraction_of_gt": None, "offline_onset_difference_seconds": None})
    return metrics, detail


def run_d14_event_evaluation(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or initialize_advanced()
    protocol = {
        **config["D14_event_matching"],
        "minimum_processed_event_coverage": RAW_EVENT_MIN_COVERAGE,
        "unscored_prediction_overlap_fraction_threshold": UNSCORED_PREDICTION_OVERLAP_FRACTION,
        "overlap_fraction_numerical_tolerance": EVENT_OVERLAP_FRACTION_EPSILON,
    }
    _save_stage_config("D14_event_level", protocol)
    from fog_detection.eda import load_sensor_data
    raw = load_sensor_data(ROOT / "data/raw/sensor_data.csv")
    _, _, metadata, _, _, folds = _load_inputs()
    all_windows = metadata.copy()
    evaluation_sources = [
        ("D3_fixed_050", "D4_threshold/D3_1D_CNN", "pred_fixed_050"),
        ("D3_validation_threshold", "D4_threshold/D3_1D_CNN", "pred_optimized"),
        ("D5_RF_threshold", "D5_rf_optimization", "pred_optimized"),
    ]
    if (ROOT / "artifacts/results/advanced/D13_temporal/D3_1D_CNN/fold_1.json").exists():
        evaluation_sources.append(("D13_temporal_CNN", "D13_temporal/D3_1D_CNN", "postprocessed_pred"))
    summaries = []; all_details = []
    for model_name, source_stage, label_col in evaluation_sources:
        files = [_paths(source_stage, fold["fold"])[2] for fold in folds]
        frames = [pd.read_csv(path) for path in files]
        predictions = pd.concat(frames, ignore_index=True)
        metrics, detail = _evaluate_event_predictions(raw, all_windows, predictions, label_col, float(protocol["minimum_temporal_overlap"]))
        summaries.append({"model": model_name, **metrics})
        for row in detail: all_details.append({"model": model_name, **row})
        print(f"D14 {model_name}: event recall={metrics['event_recall']}, false-positive events={metrics['false_positive_events']}", flush=True)
    result_dir = ROOT / "artifacts/results/advanced/D14_event_level"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(result_dir / "event_metrics.csv", index=False)
    details_frame = pd.DataFrame(all_details)
    details_frame.to_csv(result_dir / "event_details.csv", index=False)
    if not details_frame.empty:
        patient_errors = details_frame.groupby(["model", "subject_id", "status"], dropna=False).size().rename("event_count").reset_index()
        patient_errors.to_csv(result_dir / "event_errors_by_patient.csv", index=False)
        false_positive_activity = details_frame[details_frame.status == "false_positive"].groupby(["model", "activity", "activity_code"], dropna=False).size().rename("false_positive_event_count").reset_index()
        false_positive_activity.to_csv(result_dir / "false_positive_events_by_activity.csv", index=False)
        for column in ("severity", "activity"):
            breakdown = details_frame[details_frame.status.isin(["matched", "missed"])].groupby(["model", column], dropna=False).status.agg(total="count", matched=lambda values: int((values == "matched").sum())).reset_index()
            breakdown["event_sensitivity"] = breakdown["matched"] / breakdown["total"]
            breakdown.to_csv(result_dir / f"fog_sensitivity_by_{column}.csv", index=False)
        length_rows = []
        eligible = details_frame[details_frame.status.isin(["matched", "missed"])].copy()
        for _, row in eligible.iterrows():
            duration = row.get("gt_duration_seconds")
            length_group = "unknown" if pd.isna(duration) else ("short_<=1s" if duration <= 1 else ("medium_1-3s" if duration <= 3 else "long_>3s"))
            length_rows.append({"model": row.model, "length_group": length_group, "status": row.status})
        if length_rows:
            by_length = pd.DataFrame(length_rows).groupby(["model", "length_group"]).status.agg(total="count", matched=lambda values: int((values == "matched").sum())).reset_index()
            by_length["event_sensitivity"] = by_length["matched"] / by_length["total"]
            by_length.to_csv(result_dir / "fog_sensitivity_by_duration.csv", index=False)
    _plot_event_metrics(summaries)
    return {"status": "complete", "protocol": protocol, "models": summaries, "event_details_path": str(result_dir / "event_details.csv")}


def _plot_event_metrics(summaries: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not summaries: return
    df = pd.DataFrame(summaries).set_index("model")
    out = ROOT / "artifacts/figures/advanced/D14_event_metrics.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ax = df[["event_precision", "event_recall", "event_f1"]].plot.bar(figsize=(8, 5))
    ax.set(ylabel="Event-level score", xlabel="Model", title="Event-level evaluation")
    ax.tick_params(axis="x", rotation=25); ax.figure.tight_layout(); ax.figure.savefig(out, dpi=300); plt.close(ax.figure)


def _fit_cnn_experiment(windows: np.ndarray, y: np.ndarray, train_indices: np.ndarray, val_indices: np.ndarray, model_path: Path, *, dropout: float, lr: float, weight_decay: float, batch_size: int, loss_kind: str, max_epochs: int, patience: int, seed: int, architecture: str = "standard") -> tuple[FoGCNN, dict[str, Any], np.ndarray, float, str, int]:
    """Train-only normalization and validation-F1 checkpointing for CNN experiments."""
    from fog_detection.models import AdvancedFoGCNN, FocalLoss, fit_channel_scaler

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = np.asarray(windows[train_indices], dtype=np.float32)
    mean, std = fit_channel_scaler(train)
    x_train = np.nan_to_num((train - mean) / std, copy=False)
    x_val = np.nan_to_num((windows[val_indices].astype(np.float32) - mean) / std, copy=False)
    y_train = y[train_indices].astype(np.float32)
    y_val = y[val_indices].astype(np.int64)
    pos = max(float(y_train.sum()), 1.0); neg = max(float(len(y_train) - y_train.sum()), 1.0)
    if architecture == "multiscale":
        model = AdvancedFoGCNN(windows.shape[1], dropout=dropout, multiscale=True).to(device)
    else:
        model = AdvancedFoGCNN(windows.shape[1], dropout=dropout, multiscale=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if loss_kind == "weighted_bce":
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    elif loss_kind == "bce":
        criterion = torch.nn.BCEWithLogitsLoss()
    elif loss_kind.startswith("focal"):
        criterion = FocalLoss(gamma=float(loss_kind.split(":")[1]))
    else:
        raise ValueError(f"Unsupported CNN loss {loss_kind}")
    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    best_f1, best_loss, best_state, best_epoch, stale = -1.0, float("inf"), None, 0, 0
    hist = {"train_loss": [], "validation_f1": []}
    val_tensor = torch.from_numpy(x_val).to(device)
    val_target = torch.from_numpy(y_val.astype(np.float32)).to(device)
    if device.type == "cuda": torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train(); losses = []; seen = 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
            losses.append(float(loss.detach()) * len(yb)); seen += len(yb)
        model.eval()
        with torch.no_grad():
            logits = model(val_tensor)
            val_loss = float(criterion(logits, val_target))
            val_prob = torch.sigmoid(logits).cpu().numpy()
        val_f1 = float(f1_score(y_val, val_prob >= .5, zero_division=0))
        hist["train_loss"].append(sum(losses) / max(seen, 1)); hist["validation_f1"].append(val_f1)
        if (val_f1, -val_loss) > (best_f1, -best_loss):
            best_f1, best_loss, best_epoch, stale = val_f1, val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience: break
    if device.type == "cuda": torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if best_state is None: raise RuntimeError("CNN did not produce a validation checkpoint")
    model.load_state_dict(best_state); model.eval()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "mean": mean, "std": std, "channels": int(windows.shape[1]), "seed": seed, "architecture": architecture, "dropout": dropout, "best_epoch": best_epoch}, model_path)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(val_tensor)).cpu().numpy()
    details = {"history": hist, "best_epoch": best_epoch, "epochs_run": len(hist["train_loss"]), "best_validation_f1_at_050": best_f1, "pos_weight": neg / pos if loss_kind == "weighted_bce" else None, "batch_size": batch_size, "device": str(device), "parameter_count": sum(parameter.numel() for parameter in model.parameters()), "checkpoint_bytes": model_path.stat().st_size, "loss_kind": loss_kind, "architecture": architecture}
    return model, details, probabilities, elapsed, str(device), batch_size


def _plot_d4(payloads: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = ROOT / "artifacts/figures/advanced/D4_threshold"
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in sorted({row["model"] for row in payloads}):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for row in payloads:
            if row["model"] == model:
                ax.plot([x["threshold"] for x in row["validation_curve"]], [x["f1"] for x in row["validation_curve"]], label=f"Fold {row['fold']}")
        ax.set(xlabel="Validation threshold", ylabel="Validation F1", title=f"D4 validation threshold search — {model}")
        ax.legend(); fig.tight_layout(); fig.savefig(out_dir / f"{model}_validation_f1_threshold.png", dpi=300); plt.close(fig)


def _plot_d12(payloads: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not payloads: return
    df = pd.DataFrame([{"sensor": row["sensor_configuration"], "model": row["model"].rsplit("/", 1)[-1], "fold": row["fold"], "f1": row["optimized_test"]["f1"], "sensitivity": row["optimized_test"]["recall_sensitivity"], "specificity": row["optimized_test"]["specificity"]} for row in payloads])
    out = ROOT / "artifacts/figures/advanced/D12_sensor_ablation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric in zip(axes, ("f1", "sensitivity", "specificity")):
        pivot = df.groupby(["sensor", "model"])[metric].mean().unstack()
        pivot.plot.bar(ax=ax); ax.set(title=metric.replace("_", " ").title(), xlabel="Sensor configuration", ylabel=metric); ax.tick_params(axis="x", rotation=70)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)


def _plot_d6(payloads: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not payloads: return
    result_dir = ROOT / "artifacts/results/advanced/D6_feature_count"
    figure_dir = ROOT / "artifacts/figures/advanced"
    figure_dir.mkdir(parents=True, exist_ok=True)
    curves = []
    for payload in payloads:
        if payload.get("experiment") == "mRMR_optimum_k":
            curves.extend({"fold": payload["fold"], "candidate": "mRMR", **row} for row in payload["feature_count_validation_curve"])
    # Plot the unchanged 248-feature D1 RF as a reference point; it is not an
    # mRMR candidate and therefore cannot affect the selected feature count.
    for fold in range(1, 6):
        _, validation_path, _, _ = _paths("D4_threshold/D1_RF_all_features", fold)
        validation = pd.read_csv(validation_path)
        metric = _threshold_metrics(validation.true_label.to_numpy(), validation.probability.to_numpy(), .5)
        curves.append({"fold": fold, "candidate": "D1 all-feature RF reference", "k": 248, "validation_f1": metric["f1"], "training_seconds": None})
    pd.DataFrame(curves).to_csv(result_dir / "feature_count_validation_scores.csv", index=False)
    frame = pd.DataFrame(curves)
    if not frame.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for fold, group in frame.groupby("fold"):
            ax.plot(group.k, group.validation_f1, marker="o", label=f"Fold {fold}")
        ax.set(xlabel="mRMR feature count", ylabel="Validation F1 at threshold 0.5", title="D6 feature count selection")
        ax.legend(); fig.tight_layout(); fig.savefig(figure_dir / "D6_feature_count_validation_f1.png", dpi=300); plt.close(fig)
    counts: dict[str, int] = {}
    for payload in payloads:
        if payload.get("experiment") == "mRMR_optimum_k":
            for name in payload.get("selected_features", []): counts[name] = counts.get(name, 0) + 1
    if counts:
        frequency = pd.DataFrame([{"feature": key, "fold_frequency": value} for key, value in counts.items()]).sort_values(["fold_frequency", "feature"], ascending=[False, True])
        frequency.to_csv(result_dir / "selected_feature_frequency.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 7))
        shown = frequency.head(25).sort_values("fold_frequency")
        ax.barh(shown.feature, shown.fold_frequency); ax.set(xlabel="Selected folds", title="D6 selected mRMR feature frequency")
        fig.tight_layout(); fig.savefig(figure_dir / "D6_selected_feature_frequency.png", dpi=300); plt.close(fig)


def run_p0(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or initialize_advanced()
    result = {}
    result["D4"] = run_d4_threshold_optimization(config)
    result["D5"] = run_d5_rf_optimization(config)
    result["D6"] = run_d6_feature_count(config)
    result["D12"] = run_d12_sensor_ablation(config)
    return result
