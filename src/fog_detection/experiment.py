"""End-to-end cached, resumable patient-wise FoG experiments."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

from fog_detection.eda import load_sensor_data
from fog_detection.evaluation import binary_metrics, make_splits, save_split_manifest, summarize_metrics, validate_oof
from fog_detection.features import FEATURE_NAMES, cache_features, extract_features, load_feature_cache
from fog_detection.models import FoGCNN, fit_cnn, fit_random_forest, predict_cnn
from fog_detection.preprocessing import ProcessingConfig, load_windows, process_dataset
from fog_detection.selection import DiscretizedMRMR, save_ranking, training_cache_key

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAMES = ["D1_RF_all_features", "D2_RF_mRMR", "D3_1D_CNN"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_raw_checksums(raw_dir: Path) -> dict[str, Any]:
    manifest = json.loads((raw_dir / "download_manifest.json").read_text())
    checks = []
    for item in manifest["files"]:
        path = raw_dir / item["name"]
        algorithm, expected = item["checksum"].split(":", 1)
        digest = hashlib.new(algorithm)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        checks.append({"file": item["name"], "expected": expected, "actual": actual, "valid": actual == expected and path.stat().st_size == item["size_bytes"]})
    if not all(x["valid"] for x in checks):
        raise ValueError("Raw dataset checksum verification failed")
    return {"all_valid": True, "files": checks}


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _fold_run_key(split_key: str, fold: dict[str, Any], model: str, feature_key: str) -> str:
    hyperparameters = ({"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": "balanced", "n_jobs": 4} if model.startswith("D1") or model.startswith("D2") else {"architecture": "conv32-64-128-k7-5-3", "dropout": 0.3, "optimizer": "AdamW", "lr": 0.001, "weight_decay": 0.0001, "batch_size": 64, "max_epochs": 30, "patience": 5, "pos_weight": "training_fold_only"})
    body = {"split_key": split_key, "fold": fold["fold"], "train": fold["train_subjects"], "val": fold["validation_subjects"], "test": fold["test_subjects"], "model": model, "features": feature_key, "seed": 42, "hyperparameters": hyperparameters, "implementation_version": 1}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _read_cached_fold(metrics_path: Path, prediction_path: Path, run_key: str, checkpoint_path: Path) -> tuple[dict[str, Any], pd.DataFrame] | None:
    if not metrics_path.exists() or not prediction_path.exists() or not checkpoint_path.exists():
        return None
    payload = json.loads(metrics_path.read_text())
    if payload.get("run_key") != run_key:
        return None
    return payload, pd.read_csv(prediction_path)


def run_experiments(raw_dir: Path | None = None, processed_dir: Path | None = None, result_dir: Path | None = None, figure_dir: Path | None = None, smoke: bool = False) -> dict[str, Any]:
    raw_dir = raw_dir or ROOT / "data" / "raw"
    processed_dir = processed_dir or ROOT / "data" / "processed"
    result_dir = result_dir or ROOT / "artifacts" / "results"
    figure_dir = figure_dir or ROOT / "artifacts" / "figures"
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir, fold_dir, pred_dir, cache_dir = (ROOT / "artifacts" / "models", result_dir / "folds", result_dir / "predictions", processed_dir / "cache")
    for path in (model_dir, fold_dir, pred_dir, cache_dir):
        path.mkdir(parents=True, exist_ok=True)

    raw_checksums = verify_raw_checksums(raw_dir)
    source_hash = sha256_file(raw_dir / "sensor_data.csv")
    process_key_path = processed_dir / "processing_input.json"
    # Input/config hash is checked before reusing local processed windows.
    process_key = hashlib.sha256(json.dumps({"source_hash": source_hash, "config": ProcessingConfig().__dict__, "version": 3}, sort_keys=True).encode()).hexdigest()
    summary_path = processed_dir / "preprocessing_summary.json"
    cached = False
    if (processed_dir / "windows.npz").exists() and (processed_dir / "window_metadata.csv").exists() and summary_path.exists() and process_key_path.exists():
        saved_processing = json.loads(process_key_path.read_text())
        cached = saved_processing.get("process_key") == process_key and json.loads(summary_path.read_text()).get("input_hash") == source_hash and json.loads(summary_path.read_text()).get("config") == ProcessingConfig().__dict__
    if not cached:
        frame = load_sensor_data(raw_dir / "sensor_data.csv")
        process_dataset(frame, processed_dir, input_hash=source_hash)
        _save_json(process_key_path, {"process_key": process_key, "source_sha256": source_hash, "processing_implementation_version": 3})
    windows, metadata, channels, window_cache_key = load_windows(processed_dir)
    preprocessing_report = json.loads(summary_path.read_text())
    if preprocessing_report["windows"]["subjects_without_windows"]:
        raise ValueError(f"No valid sensor windows remain for subjects {preprocessing_report['windows']['subjects_without_windows']}; five-fold all-patient evaluation cannot be claimed")
    if smoke:
        # Synthetic pipeline smoke is separate; this mode uses a tiny subset
        # only to validate full model wiring without presenting it as evidence.
        keep_subjects = metadata["subject_id"].drop_duplicates().iloc[:5].tolist()
        meta_mask = metadata["subject_id"].isin(keep_subjects).to_numpy()
        idx = np.flatnonzero(meta_mask)
        windows, metadata = windows[idx], metadata.iloc[idx].reset_index(drop=True)
        if set(metadata["label"].unique()) != {0, 1}:
            raise ValueError("Smoke subset did not contain both classes")

    if len(windows) != len(metadata):
        raise AssertionError("Window and metadata cache lengths differ")
    if not np.isfinite(windows).all():
        raise AssertionError("Processed windows contain non-finite sensor values")
    feature_path = cache_dir / "features.npz"
    feature_key = hashlib.sha256(f"{window_cache_key}:features-v1".encode()).hexdigest()
    marker_path = cache_dir / "features.json"
    if feature_path.exists() and marker_path.exists() and json.loads(marker_path.read_text()).get("cache_key") == feature_key:
        feature_matrix, feature_names = load_feature_cache(feature_path)
    else:
        feature_matrix, feature_names = extract_features(windows, channels)
        cache_features(feature_matrix, feature_names, feature_path)
        _save_json(marker_path, {"cache_key": feature_key, "feature_count": len(feature_names), "feature_names": feature_names})

    folds = make_splits(metadata, seed=42, outer_folds=5)
    split_key = hashlib.sha256(json.dumps({"window_cache_key": window_cache_key, "seed": 42, "folds": [{k: f[k] for k in ("train_subjects", "validation_subjects", "test_subjects")} for f in folds]}, sort_keys=True).encode()).hexdigest()
    split_path = result_dir / "split_manifest.json"
    if split_path.exists() and json.loads(split_path.read_text()).get("split_key") != split_key:
        raise ValueError("Existing split manifest is incompatible with current windows; preserve it and use a clean results directory")
    if not split_path.exists():
        save_split_manifest(folds, split_path, split_key)

    y = metadata["label"].to_numpy(dtype=np.int64)
    all_fold_summaries: dict[str, list[dict[str, Any]]] = {name: [] for name in MODEL_NAMES}
    all_oof: list[pd.DataFrame] = []
    all_importance: dict[str, list[dict[str, float | str]]] = {name: [] for name in MODEL_NAMES}
    histories: list[dict[str, Any]] = []
    majority_rows: list[pd.DataFrame] = []
    for fold in folds:
        number = fold["fold"]
        train_i = np.asarray(fold["train_indices"], dtype=np.int64)
        val_i = np.asarray(fold["validation_indices"], dtype=np.int64)
        test_i = np.asarray(fold["test_indices"], dtype=np.int64)
        train_subjects = set(metadata.iloc[train_i]["subject_id"].astype(int))
        val_subjects = set(metadata.iloc[val_i]["subject_id"].astype(int))
        test_subjects = set(metadata.iloc[test_i]["subject_id"].astype(int))
        assert not train_subjects & val_subjects and not train_subjects & test_subjects and not val_subjects & test_subjects
        if smoke:
            # Smoke has fewer than five patients in some subsets; use one fold only.
            pass
        print(f"Fold {number}/5 | train={len(train_i)} val={len(val_i)} test={len(test_i)} windows", flush=True)
        selector = DiscretizedMRMR(30, 10)
        mrmr_key = training_cache_key(metadata.iloc[train_i]["window_id"].astype(int).tolist(), 30, 10, feature_key)
        ranking_path = result_dir / "mrmr" / f"fold_{number}.json"
        cached_ranking = None
        if ranking_path.exists():
            saved = json.loads(ranking_path.read_text())
            if saved.get("cache_key") == mrmr_key:
                cached_ranking = saved["ranking"]
        if cached_ranking is None:
            selector.fit(feature_matrix[train_i], y[train_i], feature_names)
            save_ranking(selector, ranking_path, mrmr_key)
        else:
            selector.scores_ = cached_ranking
            selector.indices_ = np.asarray([row["index"] for row in cached_ranking], dtype=np.int64)

        fold_specs = [
            (MODEL_NAMES[0], feature_matrix, np.arange(len(feature_names), dtype=np.int64)),
            (MODEL_NAMES[1], feature_matrix, selector.indices_),
        ]
        for model_name, matrix, selected in fold_specs:
            run_key = _fold_run_key(split_key, fold, model_name, feature_key + mrmr_key)
            metrics_path = fold_dir / f"{model_name}_fold{number}.json"
            prediction_path = pred_dir / f"{model_name}_fold{number}.csv"
            model_path = model_dir / f"{model_name}_fold{number}.joblib"
            importance_path = result_dir / "importance_folds" / f"{model_name}_fold{number}.csv"
            cached_fold = _read_cached_fold(metrics_path, prediction_path, run_key, model_path)
            if cached_fold:
                payload, prediction_frame = cached_fold
                all_fold_summaries[model_name].append(payload)
                all_oof.append(prediction_frame)
                if importance_path.exists():
                    all_importance[model_name].extend(pd.read_csv(importance_path).to_dict("records"))
                print(f"  {model_name}: cached", flush=True)
                continue
            estimator, training_seconds = fit_random_forest(matrix[train_i][:, selected], y[train_i])
            validation_start = time.perf_counter()
            val_prob = estimator.predict_proba(matrix[val_i][:, selected])[:, 1]
            validation_inference_seconds = time.perf_counter() - validation_start
            test_start = time.perf_counter()
            test_prob = estimator.predict_proba(matrix[test_i][:, selected])[:, 1]
            inference_seconds = time.perf_counter() - test_start
            test_pred = (test_prob >= 0.5).astype(np.int64)
            val_pred = (val_prob >= 0.5).astype(np.int64)
            metric = binary_metrics(y[test_i], test_pred, test_prob)
            payload = {"run_key": run_key, "model": model_name, "fold": number, **metric, "validation_metrics": binary_metrics(y[val_i], val_pred, val_prob), "training_seconds": training_seconds, "validation_inference_seconds": validation_inference_seconds, "inference_seconds": inference_seconds, "model_parameter_count": None, "model_bytes": None, "feature_count": int(len(selected)), "selected_features": [feature_names[i] for i in selected]}
            import joblib
            joblib.dump({"model": estimator, "features": payload["selected_features"]}, model_path)
            payload["model_bytes"] = model_path.stat().st_size
            _save_json(metrics_path, payload)
            prediction_frame = pd.DataFrame({"model": model_name, "fold": number, "window_id": metadata.iloc[test_i]["window_id"].astype(int).to_numpy(), "subject_id": metadata.iloc[test_i]["subject_id"].astype(int).to_numpy(), "true_label": y[test_i], "predicted_label": test_pred, "predicted_probability": test_prob})
            prediction_frame.to_csv(prediction_path, index=False)
            importances = estimator.feature_importances_
            fold_importance = [{"fold": number, "feature": feature_names[index], "importance": float(value)} for index, value in zip(selected, importances)]
            all_importance[model_name].extend(fold_importance)
            importance_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(fold_importance).to_csv(importance_path, index=False)
            all_fold_summaries[model_name].append(payload)
            all_oof.append(prediction_frame)
            print(f"  {model_name}: F1={metric['f1']:.3f} ({training_seconds:.1f}s fit)", flush=True)

        model_name = MODEL_NAMES[2]
        run_key = _fold_run_key(split_key, fold, model_name, feature_key + window_cache_key)
        metrics_path = fold_dir / f"{model_name}_fold{number}.json"
        prediction_path = pred_dir / f"{model_name}_fold{number}.csv"
        model_path = model_dir / f"{model_name}_fold{number}.pt"
        cached_fold = _read_cached_fold(metrics_path, prediction_path, run_key, model_path)
        if cached_fold:
            payload, prediction_frame = cached_fold
            all_fold_summaries[model_name].append(payload)
            all_oof.append(prediction_frame)
            print(f"  {model_name}: cached", flush=True)
        else:
            model, details, val_prob, training_seconds, device, batch_size = fit_cnn(windows, y, train_i, val_i, model_path, max_epochs=2 if smoke else 30, patience=1 if smoke else 5)
            validation_metrics = binary_metrics(y[val_i], (val_prob >= 0.5).astype(np.int64), val_prob)
            test_prob, inference_seconds = predict_cnn(model, windows, test_i, model_path, batch_size)
            test_pred = (test_prob >= 0.5).astype(np.int64)
            metric = binary_metrics(y[test_i], test_pred, test_prob)
            payload = {"run_key": run_key, "model": model_name, "fold": number, **metric, "validation_metrics": validation_metrics, "training_seconds": training_seconds, "validation_inference_seconds": None, "inference_seconds": inference_seconds, "model_parameter_count": details["parameter_count"], "model_bytes": details["checkpoint_bytes"], "feature_count": int(len(channels)), "cnn": details}
            _save_json(metrics_path, payload)
            history_record = {"fold": number, **details}
            histories.append(history_record)
            _save_json(result_dir / "cnn_history" / f"fold_{number}.json", history_record)
            prediction_frame = pd.DataFrame({"model": model_name, "fold": number, "window_id": metadata.iloc[test_i]["window_id"].astype(int).to_numpy(), "subject_id": metadata.iloc[test_i]["subject_id"].astype(int).to_numpy(), "true_label": y[test_i], "predicted_label": test_pred, "predicted_probability": test_prob})
            prediction_frame.to_csv(prediction_path, index=False)
            all_fold_summaries[model_name].append(payload)
            all_oof.append(prediction_frame)
            print(f"  {model_name}: F1={metric['f1']:.3f} epochs={details['epochs_run']} device={device}", flush=True)

    # Reassemble complete cached and newly computed fold artifacts uniformly.
    summaries: dict[str, Any] = {}
    oof_frames = []
    for model_name in MODEL_NAMES:
        model_payloads = [json.loads((fold_dir / f"{model_name}_fold{fold['fold']}.json").read_text()) for fold in folds]
        prediction_frames = [pd.read_csv(pred_dir / f"{model_name}_fold{fold['fold']}.csv") for fold in folds]
        model_oof = pd.concat(prediction_frames, ignore_index=True)
        summaries[model_name] = {"folds": model_payloads, **summarize_metrics(model_payloads, model_oof)}
        oof_frames.append(model_oof)
    oof = pd.concat(oof_frames, ignore_index=True)
    validate_oof(oof, set(metadata["window_id"].astype(int)), MODEL_NAMES)
    oof.to_csv(result_dir / "oof_predictions.csv", index=False)
    majority = {}
    for fold in folds:
        train_i, test_i = np.asarray(fold["train_indices"]), np.asarray(fold["test_indices"])
        majority_label = int(np.bincount(y[train_i], minlength=2).argmax())
        pred = np.full(len(test_i), majority_label, dtype=np.int64)
        majority[str(fold["fold"])] = binary_metrics(y[test_i], pred, None)
        majority_rows.append(pd.DataFrame({"fold": fold["fold"], "window_id": metadata.iloc[test_i]["window_id"].astype(int).to_numpy(), "true_label": y[test_i], "predicted_label": pred}))
    majority_oof = pd.concat(majority_rows, ignore_index=True)
    majority_metrics = binary_metrics(majority_oof.true_label, majority_oof.predicted_label)
    # Patient-level OOF metrics, pooled across each subject's held-out windows.
    patient_metrics = []
    for model_name in MODEL_NAMES:
        model_oof = oof[oof["model"] == model_name]
        for sid, group in model_oof.groupby("subject_id", sort=True):
            patient_metrics.append({"model": model_name, "subject_id": int(sid), **binary_metrics(group["true_label"], group["predicted_label"], group["predicted_probability"])})
    pd.DataFrame(patient_metrics).to_csv(result_dir / "patient_metrics.csv", index=False)
    feature_records = [{"model": model_name, **row} for model_name, rows in all_importance.items() for row in rows]
    feature_frame = pd.DataFrame(feature_records)
    if not feature_frame.empty:
        feature_frame.to_csv(result_dir / "feature_importance.csv", index=False)
    plot_names = ["signal_filter_spectrum.png", "window_class_distribution.png", "patient_fold_distribution.png", "freezing_index_class_distribution.png", "mrmr_top_features.png", "rf_feature_importance.png", "confusion_matrices.png", "roc_curves.png", "precision_recall_curves.png", "model_comparison.png", "cnn_training_history.png", "patient_performance.png"]
    report = {"status": "smoke_only" if smoke else "complete", "raw_checksums": raw_checksums, "source_sha256": source_hash, "window_cache_key": window_cache_key, "feature_cache_key": feature_key, "split_key": split_key, "sample_count": len(windows), "window_count": len(metadata), "selected_channels": channels, "feature_count": len(feature_names), "feature_names": feature_names, "split_manifest": str(split_path), "checkpoint_directory": str(model_dir), "figure_paths": [str(figure_dir / name) for name in plot_names] if not smoke else [], "model_summaries": summaries, "model_comparison": [{"model": name, **{metric: summaries[name]["pooled_oof"].get(metric) for metric in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "average_precision", "balanced_accuracy")}} for name in MODEL_NAMES], "majority_class_baseline_by_fold": majority, "majority_class_baseline_pooled_oof": majority_metrics, "patient_metrics_csv": str(result_dir / "patient_metrics.csv"), "oof_csv": str(result_dir / "oof_predictions.csv"), "feature_methodology": {"per_channel_features": list(FEATURE_NAMES), "features_per_channel": 10, "additional_freezing_index_features": "selected ankle accelerometer x/y/z axes plus acceleration magnitude per ankle placement present", "fft": "unwindowed rFFT; one-sided power |X[k]|^2/N with interior positive-frequency bins doubled; sum of bins equals time-domain sum(x^2) by Parseval", "frequency_resolution_hz": 0.5, "signal_energy": "sum(x[n]^2)", "rms": "sqrt(mean(x[n]^2))", "energy_rms_relationship": "signal_energy = sample_count * RMS^2", "band_power": "sum one-sided spectral power for bins in band", "locomotion_band_hz": "0.5 <= f < 3", "freezing_band_hz": "3 <= f <= 8", "freezing_index": "freezing_band_power / locomotion_band_power", "freezing_index_epsilon": 1e-12, "near_zero_denominator": "FI set to 0 when locomotion band power <= epsilon; no infinite ratios", "axis_orientation": "axis letters retained; no unverified vertical-axis interpretation"}, "metrics_definitions": {"accuracy": "(TP+TN)/N", "precision": "TP/(TP+FP)", "recall_sensitivity": "TP/(TP+FN)", "specificity": "TN/(TN+FP)", "f1": "2*precision*recall/(precision+recall)", "roc_auc": "area under ROC from probabilities", "average_precision": "step-wise weighted mean of precision over recall increments; reported as AP, not trapezoidal PR-AUC", "balanced_accuracy": "(sensitivity+specificity)/2", "miss_rate": "FN/(TP+FN)", "false_alarm_rate": "FP/(FP+TN)"}}
    _save_json(result_dir / "experiment_summary.json", report)
    if not smoke:
        make_figures(raw_dir, processed_dir, result_dir, figure_dir, report, oof, metadata, windows, channels)
    return report


def make_figures(raw_dir: Path, processed_dir: Path, result_dir: Path, figure_dir: Path, report: dict[str, Any], oof: pd.DataFrame, metadata: pd.DataFrame, windows: np.ndarray, channels: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    figure_dir.mkdir(parents=True, exist_ok=True)
    # Raw/filtered time-domain and spectrum comparison from a real processed window.
    raw = load_sensor_data(raw_dir / "sensor_data.csv")
    chosen_channel = channels[0]
    meta = metadata.iloc[0]
    rec = raw[(raw.subjectID == meta.subject_id) & (raw.sessionID == meta.session_id) & (raw.taskID == meta.task_id)]
    rec = rec.iloc[(rec.timestamp - meta.start_timestamp).abs().argsort()[:120]].sort_values("timestamp")
    raw_x = rec[chosen_channel].to_numpy(dtype=float)
    filtered_x = windows[0, channels.index(chosen_channel)]
    t = np.arange(len(filtered_x)) / 60.0
    fig, axes = plt.subplots(2, 1, figsize=(8, 5))
    axes[0].plot(t, raw_x, label="Raw", linewidth=0.8)
    axes[0].plot(t, filtered_x, label="Filtered", linewidth=0.9)
    axes[0].set(xlabel="Time (s)", ylabel=chosen_channel, title=f"Raw and zero-phase filtered window (FoG label={int(meta.label)})")
    axes[0].legend()
    freq = np.fft.rfftfreq(120, 1 / 60)
    for x, label in ((raw_x, "Raw"), (filtered_x, "Filtered")):
        spec = np.abs(np.fft.rfft(x - np.mean(x))) ** 2 / 120
        axes[1].plot(freq, spec, label=label)
    axes[1].axvspan(0.5, 3, alpha=0.16, label="Locomotion 0.5–<3 Hz")
    axes[1].axvspan(3, 8, alpha=0.16, label="Freezing 3–8 Hz")
    axes[1].set(xlim=(0, 20), xlabel="Frequency (Hz; 0.5 Hz resolution)", ylabel="One-sided spectral power", title="Window spectrum and frequency bands")
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figure_dir / "signal_filter_spectrum.png", dpi=300); plt.close(fig)

    # Window class and patient fold distributions.
    fig, ax = plt.subplots(figsize=(5, 3.5)); metadata.label.value_counts().sort_index().plot.bar(ax=ax, color=["#5577aa", "#bb6644"]); ax.set(xticklabels=["No-FoG", "FoG"], xlabel="Window class", ylabel="Windows", title="Processed window class distribution"); fig.tight_layout(); fig.savefig(figure_dir / "window_class_distribution.png", dpi=300); plt.close(fig)
    from fog_detection.features import extract_features
    feature_matrix, feature_names = extract_features(windows, channels)
    fi_name = next((name for name in feature_names if name.endswith("acc_x__freezing_index")), None)
    if fi_name is not None:
        fi = feature_matrix[:, feature_names.index(fi_name)]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for label, name in ((0, "No-FoG"), (1, "FoG")):
            ax.hist(fi[metadata.label.to_numpy() == label], bins=30, density=True, alpha=0.55, label=name)
        ax.set(xlabel="Freezing Index (band-power ratio)", ylabel="Density", title=f"Ankle acceleration FI by window label ({fi_name.split('__')[0]})"); ax.legend(); fig.tight_layout(); fig.savefig(figure_dir / "freezing_index_class_distribution.png", dpi=300); plt.close(fig)
    manifest = json.loads((result_dir / "split_manifest.json").read_text())
    fold_rows = [{"subject": sid, "fold": f["fold"], "role": role} for f in manifest["folds"] for role in ("train_subjects", "validation_subjects", "test_subjects") for sid in f[role]]
    fold_df = pd.DataFrame(fold_rows).drop_duplicates()
    fig, ax = plt.subplots(figsize=(8, 5));
    for role, marker in (("train_subjects", "s"), ("validation_subjects", "o"), ("test_subjects", "X")):
        part = pd.DataFrame([{"subject": sid, "fold": f["fold"]} for f in manifest["folds"] for sid in f[role]])
        ax.scatter(part.subject, part.fold, marker=marker, label=role.replace("_subjects", ""))
    ax.set(xlabel="Subject ID", ylabel="Outer fold", title="Patient-level train/validation/test assignment", yticks=range(1, 6)); ax.legend(); fig.tight_layout(); fig.savefig(figure_dir / "patient_fold_distribution.png", dpi=300); plt.close(fig)

    # RF confusion matrices, ROC/PR curves, and aggregate model comparison.
    summaries = report["model_summaries"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, model in zip(axes, MODEL_NAMES):
        subset = oof[oof.model == model]
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(subset.true_label, subset.predicted_label, labels=[0, 1])
        ax.imshow(cm, cmap="Blues"); ax.set(title=model.replace("_", " "), xticks=[0, 1], yticks=[0, 1], xticklabels=["No-FoG", "FoG"], yticklabels=["No-FoG", "FoG"], xlabel="Predicted", ylabel="True")
        for (i, j), value in np.ndenumerate(cm): ax.text(j, i, f"{value:,}", ha="center", va="center")
    fig.tight_layout(); fig.savefig(figure_dir / "confusion_matrices.png", dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    for model in MODEL_NAMES:
        subset = oof[oof.model == model]; fpr, tpr, _ = roc_curve(subset.true_label, subset.predicted_probability); ax.plot(fpr, tpr, label=f"{model} (AUC={summaries[model]['pooled_oof']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8); ax.set(xlabel="False positive rate", ylabel="Sensitivity", title="Pooled out-of-fold ROC"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figure_dir / "roc_curves.png", dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    for model in MODEL_NAMES:
        subset = oof[oof.model == model]; precision, recall, _ = precision_recall_curve(subset.true_label, subset.predicted_probability); ax.plot(recall, precision, label=f"{model} (AP={summaries[model]['pooled_oof']['average_precision']:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Pooled out-of-fold Precision–Recall"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figure_dir / "precision_recall_curves.png", dpi=300); plt.close(fig)
    metrics = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "average_precision", "balanced_accuracy"]
    fig, ax = plt.subplots(figsize=(10, 4.5)); x = np.arange(len(metrics)); width = 0.24
    for j, model in enumerate(MODEL_NAMES):
        values = [summaries[model]["fold_mean_and_sample_std"][metric]["mean"] for metric in metrics]
        ax.bar(x + (j - 1) * width, values, width, label=model)
    ax.set(xticks=x, xticklabels=metrics, ylim=(0, 1), ylabel="Score", title="Fold mean model comparison"); ax.tick_params(axis="x", rotation=25); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figure_dir / "model_comparison.png", dpi=300); plt.close(fig)

    # Fold-wise mRMR ranking, RF importances, CNN curves and per-patient F1.
    ranking_files = sorted((result_dir / "mrmr").glob("fold_*.json"))
    if ranking_files:
        rankings = [json.loads(p.read_text())["ranking"] for p in ranking_files]
        counts: dict[str, int] = {}
        for rank in rankings:
            for row in rank[:20]: counts[row["feature"]] = counts.get(row["feature"], 0) + 1
        top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:20]
        fig, ax = plt.subplots(figsize=(8, 6)); ax.barh([x[0] for x in top][::-1], [x[1] for x in top][::-1]); ax.set(xlabel="Number of folds in top 20", title="mRMR selected features"); fig.tight_layout(); fig.savefig(figure_dir / "mrmr_top_features.png", dpi=300); plt.close(fig)
    imp = pd.read_csv(result_dir / "feature_importance.csv") if (result_dir / "feature_importance.csv").exists() else pd.DataFrame()
    if not imp.empty:
        imp = imp[imp.model == MODEL_NAMES[0]]
        imp = imp.groupby("feature").importance.mean().nlargest(20).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6)); imp.plot.barh(ax=ax); ax.set(xlabel="Mean RF feature importance", title="D1 Random Forest feature importance"); fig.tight_layout(); fig.savefig(figure_dir / "rf_feature_importance.png", dpi=300); plt.close(fig)
    histories = []
    for p in sorted((result_dir / "cnn_history").glob("fold_*.json")):
        histories.append(json.loads(p.read_text()))
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for h in histories:
            e = np.arange(1, len(h["history"]["train_loss"]) + 1); axes[0].plot(e, h["history"]["train_loss"], alpha=0.7); axes[0].plot(e, h["history"]["validation_loss"], linestyle="--", alpha=0.7); axes[1].plot(e, h["history"]["validation_f1"], label=f"Fold {h['fold']}")
        axes[0].set(xlabel="Epoch", ylabel="BCE loss", title="CNN train (solid) / validation (dashed)"); axes[1].set(xlabel="Epoch", ylabel="Validation F1", title="CNN validation F1", ylim=(0, 1)); axes[1].legend(); fig.tight_layout(); fig.savefig(figure_dir / "cnn_training_history.png", dpi=300); plt.close(fig)
    patient = pd.read_csv(result_dir / "patient_metrics.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for model in MODEL_NAMES:
        part = patient[patient.model == model]; ax.plot(part.subject_id, part.f1, marker="o", label=model)
    ax.set(xlabel="Subject ID", ylabel="F1", ylim=(0, 1), title="Held-out patient performance"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figure_dir / "patient_performance.png", dpi=300); plt.close(fig)
