"""Validate and summarize pooled out-of-fold advanced FoG experiments."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from fog_detection.advanced import ROOT, SENSOR_CONFIGS, _load_inputs, _paths, _threshold_metrics
from fog_detection.evaluation import binary_metrics, validate_oof


ADVANCED = ROOT / "artifacts/results/advanced"
FIGURES = ROOT / "artifacts/figures/advanced"
METRIC_NAMES = ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "average_precision", "balanced_accuracy")


def _required_oof_variants() -> set[str]:
    """List every model/variant required for a complete D4-D13 summary."""
    required = set()
    for model in ("D1_RF_all_features", "D2_RF_mRMR", "D3_1D_CNN"):
        required.update({f"D4_threshold/{model}::fixed_050", f"D4_threshold/{model}::optimized"})
    for stage in ("D5_rf_optimization", "D6_feature_count", "D6_D5param_plus_mRMR", "D7_cnn_optimization", "D8_multiscale_cnn"):
        required.update({f"{stage}::fixed_050", f"{stage}::optimized"})
    for loss in ("unweighted_bce", "weighted_bce", "focal_gamma_1", "focal_gamma_2"):
        stage = f"D9_focal_loss/{loss}"
        required.update({f"{stage}::fixed_050", f"{stage}::optimized"})
    for variant in ("all_features", "mrmr_optimum_k"):
        stage = f"D10_xgboost/{variant}"
        required.update({f"{stage}::fixed_050", f"{stage}::optimized"})
    for strategy in ("RF_CNN", "RF_XGBoost_CNN"):
        stage = f"D11_ensemble/{strategy}"
        required.update({f"{stage}::fixed_050", f"{stage}::optimized"})
    for sensor in SENSOR_CONFIGS:
        for model in ("RF", "CNN"):
            stage = f"D12_sensor_ablation/{sensor}/{model}"
            required.update({f"{stage}::fixed_050", f"{stage}::optimized"})
    for model in ("D3_1D_CNN", "D5_RF_optimized"):
        required.add(f"D13_temporal/{model}::postprocessed")
    return required


def _oof_completeness(available: set[str]) -> tuple[str, list[str]]:
    missing = sorted(_required_oof_variants() - available)
    return ("partial" if missing else "complete"), missing


def _measured_training_compute_seconds(training_seconds: object, search_training_seconds: object) -> float | None:
    """Prefer a recorded search total that already includes candidate fits."""
    if search_training_seconds is not None and pd.notna(search_training_seconds):
        return float(search_training_seconds)
    if training_seconds is not None and pd.notna(training_seconds):
        return float(training_seconds)
    return None


def _variants(path: Path) -> list[tuple[str, str]]:
    frame_columns = set(pd.read_csv(path, nrows=0).columns)
    stage = path.parent.relative_to(ADVANCED).as_posix()
    if stage.startswith("D13_temporal/"):
        return [("postprocessed", "postprocessed_pred")] if "postprocessed_pred" in frame_columns else []
    output = []
    if "pred_fixed_050" in frame_columns:
        output.append(("fixed_050", "pred_fixed_050"))
    if "pred_optimized" in frame_columns:
        output.append(("optimized", "pred_optimized"))
    return output


def _load_oof() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, list[dict[str, object]], list[str]]:
    _, _, metadata, _, _, folds = _load_inputs()
    expected = set(metadata.window_id.astype(int))
    entries: dict[str, list[pd.DataFrame]] = {}
    fold_rows = []
    cost_rows = []
    for path in sorted(ADVANCED.rglob("fold_*_test.csv")):
        stage = path.parent.relative_to(ADVANCED).as_posix()
        fold = int(path.stem.split("_")[1])
        frame = pd.read_csv(path)
        metrics_path = path.with_name(f"fold_{fold}.json")
        payload = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        for variant, prediction_column in _variants(path):
            key = f"{stage}::{variant}"
            subset = frame[["window_id", "subject_id", "true_label", "probability", prediction_column]].copy()
            subset = subset.rename(columns={prediction_column: "predicted_label"})
            subset["predicted_label"] = subset.predicted_label.astype(np.int64)
            subset["model"] = key
            entries.setdefault(key, []).append(subset)
            metrics = binary_metrics(subset.true_label, subset.predicted_label, subset.probability)
            fold_rows.append({"model": key, "stage": stage, "variant": variant, "fold": fold, **metrics})
            if variant == "optimized" or variant == "postprocessed":
                source_payload = payload
                if stage.startswith("D4_threshold/"):
                    baseline_path = ROOT / "artifacts/results/folds" / f"{payload.get('model', '')}_fold{fold}.json"
                    if baseline_path.exists():
                        source_payload = json.loads(baseline_path.read_text())
                search_seconds = source_payload.get("search_training_seconds")
                if stage == "D5_rf_optimization":
                    search_seconds = sum(item.get("training_seconds", 0.0) for item in payload.get("candidate_results", [])) + payload.get("training_seconds", 0.0)
                elif stage in ("D6_feature_count", "D6_D5param_plus_mRMR"):
                    search_seconds = payload.get("selection_seconds", 0.0) + sum(item.get("training_seconds", 0.0) for item in payload.get("feature_count_validation_curve", [])) + payload.get("training_seconds", 0.0)
                elif stage == "D7_cnn_optimization":
                    search_seconds = sum(item.get("training_seconds", 0.0) for item in payload.get("candidates", []) if not item.get("parameters", {}).get("baseline"))
                cost_rows.append({
                    "model": key, "fold": fold,
                    "training_seconds": source_payload.get("training_seconds"),
                    "search_training_seconds": search_seconds,
                    "measured_training_compute_seconds": _measured_training_compute_seconds(source_payload.get("training_seconds"), search_seconds),
                    "inference_seconds": source_payload.get("inference_seconds"),
                    "model_bytes": source_payload.get("model_bytes"),
                    "parameter_count": source_payload.get("parameter_count", source_payload.get("model_parameter_count")),
                    "feature_count": source_payload.get("feature_count", source_payload.get("selected_k", source_payload.get("channel_count", len(source_payload.get("channels", [])) or None))),
                })

    oof: dict[str, pd.DataFrame] = {}
    all_rows = []
    for key, frames in entries.items():
        pooled = pd.concat(frames, ignore_index=True).sort_values("window_id", kind="stable").reset_index(drop=True)
        if pooled.window_id.duplicated().any() or set(pooled.window_id.astype(int)) != expected:
            missing = sorted(expected - set(pooled.window_id.astype(int)))
            duplicated = pooled.loc[pooled.window_id.duplicated(), "window_id"].astype(int).tolist()
            raise AssertionError(f"OOF validation failed for {key}: missing={missing[:10]}, duplicated={duplicated[:10]}")
        oof[key] = pooled
        all_rows.append(pooled[["model", "window_id"]])
    validate_oof(pd.concat(all_rows, ignore_index=True), expected, sorted(oof))
    missing = sorted(_required_oof_variants() - set(oof))
    return oof, pd.DataFrame(fold_rows), pd.DataFrame(cost_rows), folds, missing


def _pooled_tables(oof: dict[str, pd.DataFrame], folds: pd.DataFrame, costs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pooled_rows, patient_rows = [], []
    for key, frame in oof.items():
        pooled_rows.append({"model": key, **binary_metrics(frame.true_label, frame.predicted_label, frame.probability)})
        for subject, group in frame.groupby("subject_id", sort=True):
            patient_rows.append({"model": key, "subject_id": int(subject), **binary_metrics(group.true_label, group.predicted_label, group.probability)})
    return pd.DataFrame(pooled_rows), folds, pd.DataFrame(patient_rows), costs


def _paired_subject_bootstrap(oof: dict[str, pd.DataFrame], replicates: int = 1000) -> pd.DataFrame:
    pairs = [
        ("D4_threshold/D1_RF_all_features::fixed_050", "D4_threshold/D1_RF_all_features::optimized"),
        ("D4_threshold/D2_RF_mRMR::fixed_050", "D4_threshold/D2_RF_mRMR::optimized"),
        ("D4_threshold/D3_1D_CNN::fixed_050", "D4_threshold/D3_1D_CNN::optimized"),
        ("D5_rf_optimization::optimized", "D4_threshold/D1_RF_all_features::optimized"),
        ("D7_cnn_optimization::optimized", "D4_threshold/D3_1D_CNN::optimized"),
        ("D8_multiscale_cnn::optimized", "D4_threshold/D3_1D_CNN::optimized"),
        ("D10_xgboost/all_features::optimized", "D5_rf_optimization::optimized"),
        ("D11_ensemble/RF_CNN::optimized", "D5_rf_optimization::optimized"),
        ("D11_ensemble/RF_XGBoost_CNN::optimized", "D5_rf_optimization::optimized"),
    ]
    rng = np.random.default_rng(42)
    rows = []
    for candidate, reference in pairs:
        if candidate not in oof or reference not in oof:
            continue
        a, b = oof[candidate], oof[reference]
        if not np.array_equal(a.window_id, b.window_id) or not np.array_equal(a.true_label, b.true_label):
            raise AssertionError(f"Paired comparison windows differ: {candidate} vs {reference}")
        subjects = np.sort(a.subject_id.unique())
        subject_indices = {subject: np.flatnonzero(a.subject_id.to_numpy() == subject) for subject in subjects}
        deltas = {metric: [] for metric in ("f1", "recall_sensitivity", "precision")}
        for _ in range(replicates):
            draw = rng.choice(subjects, size=len(subjects), replace=True)
            indices = np.concatenate([subject_indices[subject] for subject in draw])
            metric_a = binary_metrics(a.true_label.to_numpy()[indices], a.predicted_label.to_numpy()[indices], a.probability.to_numpy()[indices])
            metric_b = binary_metrics(b.true_label.to_numpy()[indices], b.predicted_label.to_numpy()[indices], b.probability.to_numpy()[indices])
            for metric in deltas:
                if metric_a[metric] is not None and metric_b[metric] is not None:
                    deltas[metric].append(metric_a[metric] - metric_b[metric])
        for metric, values in deltas.items():
            rows.append({"candidate": candidate, "reference": reference, "metric": metric, "replicates": len(values), "mean_difference": float(np.mean(values)) if values else None, "ci_2_5": float(np.percentile(values, 2.5)) if values else None, "ci_97_5": float(np.percentile(values, 97.5)) if values else None, "resampling_unit": "patient"})
    return pd.DataFrame(rows)


def _profile_missing_rf_inference(costs: pd.DataFrame) -> pd.DataFrame:
    """Measure RF/XGBoost prediction latency for saved CPU models lacking it in fold JSON."""
    missing = costs.index[costs.inference_seconds.isna()].tolist()
    if not missing:
        return costs
    _, feature_matrix, metadata, _, feature_names, _ = _load_inputs()
    window_to_index = {int(window_id): index for index, window_id in enumerate(metadata.window_id)}
    for row_index in missing:
        row = costs.loc[row_index]
        stage = str(row.model).split("::", 1)[0]
        if not (stage in ("D5_rf_optimization", "D6_feature_count", "D6_D5param_plus_mRMR") or (stage.startswith("D12_sensor_ablation/") and stage.endswith("/RF"))):
            continue
        fold = int(row.fold)
        model_path = ROOT / "artifacts/models/advanced" / stage / f"fold_{fold}.joblib"
        if not model_path.exists():
            continue
        bundle = __import__("joblib").load(model_path)
        selected = np.asarray(bundle.get("feature_indices", [feature_names.index(name) for name in bundle["features"]]), dtype=np.int64)
        test_frame = pd.read_csv(_paths(stage, fold)[2]).sort_values("window_id", kind="stable")
        indices = np.asarray([window_to_index[int(value)] for value in test_frame.window_id], dtype=np.int64)
        start = time.perf_counter()
        probability = bundle["model"].predict_proba(feature_matrix[indices][:, selected])[:, 1]
        elapsed = time.perf_counter() - start
        if not np.allclose(probability, test_frame.probability.to_numpy(), rtol=1e-5, atol=1e-6):
            raise AssertionError(f"Inference profile changed predictions for {stage} fold {fold}")
        costs.loc[row_index, "inference_seconds"] = elapsed
    return costs


def _plot_oof(oof: dict[str, pd.DataFrame], pooled: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    primary = [
        "D4_threshold/D1_RF_all_features::optimized",
        "D4_threshold/D2_RF_mRMR::optimized",
        "D4_threshold/D3_1D_CNN::optimized",
        "D5_rf_optimization::optimized",
        "D7_cnn_optimization::optimized",
        "D8_multiscale_cnn::optimized",
        "D10_xgboost/all_features::optimized",
        "D11_ensemble/RF_CNN::optimized",
        "D11_ensemble/RF_XGBoost_CNN::optimized",
    ]
    selected = pooled[pooled.model.isin(primary)].set_index("model")
    if not selected.empty:
        axes = selected[["f1", "recall_sensitivity", "precision", "average_precision"]].plot.bar(figsize=(16, 6), rot=55)
        axes.set_ylabel("Pooled OOF score")
        axes.set_title("Primary models — pooled out-of-fold performance")
        axes.legend(["F1", "Sensitivity", "Precision", "Average precision"])
        axes.figure.tight_layout()
        axes.figure.savefig(FIGURES / "pooled_oof_primary_comparison.png", dpi=300)
        plt.close(axes.figure)

    curve_keys = [key for key in primary if key in oof]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for key in curve_keys:
        frame = oof[key]
        fpr, tpr, _ = roc_curve(frame.true_label, frame.probability)
        precision, recall, _ = precision_recall_curve(frame.true_label, frame.probability)
        ap = binary_metrics(frame.true_label, frame.predicted_label, frame.probability)["average_precision"]
        axes[0].plot(fpr, tpr, label=key.split("::")[0].split("/")[-1])
        axes[1].plot(recall, precision, label=f"{key.split('::')[0].split('/')[-1]} (AP={ap:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Pooled OOF ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Pooled OOF precision–recall")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "pooled_oof_roc_pr.png", dpi=300); plt.close(fig)

    matrix_keys = [
        "D4_threshold/D1_RF_all_features::fixed_050",
        "D4_threshold/D1_RF_all_features::optimized",
        "D4_threshold/D2_RF_mRMR::fixed_050",
        "D4_threshold/D2_RF_mRMR::optimized",
        "D4_threshold/D3_1D_CNN::fixed_050",
        "D4_threshold/D3_1D_CNN::optimized",
        "D5_rf_optimization::optimized",
        "D7_cnn_optimization::optimized",
        "D8_multiscale_cnn::optimized",
        "D10_xgboost/all_features::optimized",
        "D11_ensemble/RF_CNN::optimized",
    ]
    matrix_keys = [key for key in matrix_keys if key in oof]
    if matrix_keys:
        rows = int(np.ceil(len(matrix_keys) / 4))
        fig, axes = plt.subplots(rows, 4, figsize=(14, 3.4 * rows), squeeze=False)
        for ax, key in zip(axes.flat, matrix_keys):
            metrics = binary_metrics(oof[key].true_label, oof[key].predicted_label, oof[key].probability)
            matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
            ax.imshow(matrix, cmap="Blues")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No-FoG", "FoG"], yticklabels=["No-FoG", "FoG"], title=key.split("::")[0].split("/")[-1], xlabel="Predicted", ylabel="True")
            for (i, j), value in np.ndenumerate(matrix): ax.text(j, i, f"{value:,}", ha="center", va="center")
        for ax in axes.flat[len(matrix_keys):]: ax.axis("off")
        fig.tight_layout(); fig.savefig(FIGURES / "pooled_oof_confusion_matrices.png", dpi=300); plt.close(fig)


def _plot_selection_diagnostics() -> None:
    threshold_rows = []
    for path in sorted((ADVANCED / "D4_threshold").glob("*/fold_*_validation.csv")):
        model = path.parent.name
        fold = int(path.stem.split("_")[1])
        frame = pd.read_csv(path)
        for threshold in np.asarray(json.loads((ADVANCED / "experiment_config.json").read_text())["thresholds"]):
            metrics = _threshold_metrics(frame.true_label.to_numpy(), frame.probability.to_numpy(), float(threshold))
            threshold_rows.append({"model": model, "fold": fold, "threshold": threshold, **metrics})
    if threshold_rows:
        curves = pd.DataFrame(threshold_rows)
        curves.to_csv(ADVANCED / "D4_threshold" / "validation_threshold_metrics.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        for ax, metric in zip(axes, ("f1", "recall_sensitivity", "specificity")):
            for (model, fold), group in curves.groupby(["model", "fold"]):
                ax.plot(group.threshold, group[metric], alpha=.6, label=f"{model} F{fold}")
            ax.set(xlabel="Validation threshold", ylabel=metric, title=metric.replace("_", " ").title())
        axes[-1].legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(FIGURES / "D4_validation_threshold_metrics.png", dpi=300); plt.close(fig)

    rf_rows = []
    for fold in range(1, 6):
        path = ADVANCED / "D5_rf_optimization" / f"fold_{fold}.json"
        if not path.exists(): continue
        payload = json.loads(path.read_text())
        for row in payload.get("candidate_results", []):
            rf_rows.append({"fold": fold, "candidate_id": row["candidate_id"], "validation_f1_at_050": row["validation"]["f1"], "parameters": json.dumps(row["parameters"], sort_keys=True)})
    if rf_rows:
        result = pd.DataFrame(rf_rows)
        result.to_csv(ADVANCED / "D5_rf_optimization" / "candidate_validation_scores.csv", index=False)
        average = result.groupby(["candidate_id", "parameters"], as_index=False).validation_f1_at_050.mean()
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(average.candidate_id.astype(str), average.validation_f1_at_050)
        ax.set(xlabel="Fixed candidate ID", ylabel="Mean validation F1 at 0.50", title="D5 RF candidate validation scores")
        fig.tight_layout(); fig.savefig(FIGURES / "D5_rf_candidates_validation_f1.png", dpi=300); plt.close(fig)


def _plot_patient_performance(patients: pd.DataFrame) -> None:
    keys = [
        "D4_threshold/D1_RF_all_features::fixed_050",
        "D4_threshold/D3_1D_CNN::fixed_050",
        "D4_threshold/D3_1D_CNN::optimized",
        "D5_rf_optimization::optimized",
        "D7_cnn_optimization::optimized",
        "D10_xgboost/all_features::optimized",
        "D11_ensemble/RF_XGBoost_CNN::optimized",
        "D13_temporal/D3_1D_CNN::postprocessed",
    ]
    selected = patients[patients.model.isin(keys)]
    if selected.empty:
        return
    matrix = selected.pivot(index="subject_id", columns="model", values="f1").sort_index()
    matrix = matrix.reindex(columns=[key for key in keys if key in matrix.columns])
    labels = [key.split("::")[0].split("/")[-1] + "\n" + key.split("::")[-1] for key in matrix.columns]
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(11, len(labels) * 1.5), 8))
    image = ax.imshow(matrix.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set(xticks=np.arange(len(labels)), xticklabels=labels, yticks=np.arange(len(matrix.index)), yticklabels=matrix.index.astype(str), xlabel="Model / threshold", ylabel="Held-out patient", title="Per-patient F1 across pooled out-of-fold predictions")
    ax.tick_params(axis="x", rotation=30)
    fig.colorbar(image, ax=ax, label="F1")
    fig.tight_layout(); fig.savefig(FIGURES / "per_patient_f1_primary.png", dpi=300); plt.close(fig)


def _plot_model_costs(costs: pd.DataFrame) -> None:
    keys = [
        "D4_threshold/D1_RF_all_features::optimized",
        "D4_threshold/D3_1D_CNN::optimized",
        "D5_rf_optimization::optimized",
        "D6_feature_count::optimized",
        "D6_D5param_plus_mRMR::optimized",
        "D7_cnn_optimization::optimized",
        "D8_multiscale_cnn::optimized",
        "D9_focal_loss/weighted_bce::optimized",
        "D10_xgboost/all_features::optimized",
        "D10_xgboost/mrmr_optimum_k::optimized",
    ]
    selected = costs[costs.model.isin(keys)].copy()
    if selected.empty:
        return
    summary = selected.groupby("model", sort=False).median(numeric_only=True)
    summary = summary.reindex([key for key in keys if key in summary.index])
    labels = [key.split("::")[0].split("/")[-1] for key in summary.index]
    positions = np.arange(len(labels))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    times = summary.measured_training_compute_seconds
    sizes = summary.model_bytes / (1024 * 1024)
    valid_times = times.notna()
    valid_sizes = sizes.notna()
    axes[0].bar(positions[valid_times], times[valid_times])
    axes[0].set(xticks=positions[valid_times], xticklabels=np.asarray(labels)[valid_times.to_numpy()], ylabel="Seconds per fold", title="Median recorded training compute")
    axes[1].bar(positions[valid_sizes], sizes[valid_sizes])
    axes[1].set(xticks=positions[valid_sizes], xticklabels=np.asarray(labels)[valid_sizes.to_numpy()], ylabel="MiB", title="Median saved model size")
    for ax in axes:
        ax.tick_params(axis="x", rotation=40)
    fig.suptitle("Measured model training cost and checkpoint size")
    fig.tight_layout(); fig.savefig(FIGURES / "model_cost_size_comparison.png", dpi=300); plt.close(fig)


def _plot_event_error_breakdowns() -> None:
    event_dir = ADVANCED / "D14_event_level"
    severity_path = event_dir / "fog_sensitivity_by_severity.csv"
    duration_path = event_dir / "fog_sensitivity_by_duration.csv"
    activity_path = event_dir / "false_positive_events_by_activity.csv"
    if not all(path.exists() for path in (severity_path, duration_path, activity_path)):
        return
    severity = pd.read_csv(severity_path)
    duration = pd.read_csv(duration_path)
    activity = pd.read_csv(activity_path)
    if severity.empty and duration.empty and activity.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, frame, category, metric, title in (
        (axes[0], severity, "severity", "event_sensitivity", "Event sensitivity by FoG severity"),
        (axes[1], duration, "length_group", "event_sensitivity", "Event sensitivity by duration"),
        (axes[2], activity, "activity", "false_positive_event_count", "False-positive events by activity"),
    ):
        if frame.empty:
            ax.axis("off")
            continue
        plot = frame.pivot(index=category, columns="model", values=metric).fillna(0)
        plot.plot.bar(ax=ax)
        ax.set(title=title, xlabel="", ylabel="Sensitivity" if metric == "event_sensitivity" else "Events")
        ax.tick_params(axis="x", rotation=35)
        if ax.get_legend() is not None:
            ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIGURES / "D14_event_error_breakdowns.png", dpi=300); plt.close(fig)


def main() -> None:
    oof, fold_metrics, costs, _, missing = _load_oof()
    costs = _profile_missing_rf_inference(costs)
    pooled, fold_metrics, patients, costs = _pooled_tables(oof, fold_metrics, costs)
    bootstrap = _paired_subject_bootstrap(oof)
    result_dir = ADVANCED / "summary"
    result_dir.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(result_dir / "pooled_oof_metrics.csv", index=False)
    fold_metrics.to_csv(result_dir / "fold_metrics.csv", index=False)
    patients.to_csv(result_dir / "per_patient_metrics.csv", index=False)
    costs.to_csv(result_dir / "model_costs.csv", index=False)
    bootstrap.to_csv(result_dir / "paired_patient_bootstrap.csv", index=False)
    pooled_key = pd.concat([frame.assign(model=key) for key, frame in oof.items()], ignore_index=True)
    pooled_key.to_csv(result_dir / "oof_predictions.csv", index=False)
    expected_ids = sorted(pd.read_csv(ROOT / "data/processed/window_metadata.csv").window_id.astype(int))
    status, missing = _oof_completeness(set(oof))
    _json_manifest = {
        "status": status,
        "window_count": len(expected_ids),
        "window_ids_sha256": hashlib.sha256(np.asarray(expected_ids, dtype=np.int64).tobytes()).hexdigest(),
        "models_and_variants": len(oof),
        "required_models_and_variants": len(_required_oof_variants()),
        "missing_required_models_and_variants": missing,
        "each_model_variant_has_exactly_once_oof_predictions": True,
        "bootstrap_unit": "patient",
        "bootstrap_replicates": 1000,
        "exploratory": True,
    }
    (result_dir / "oof_manifest.json").write_text(json.dumps(_json_manifest, indent=2) + "\n", encoding="utf-8")
    _plot_oof(oof, pooled)
    _plot_patient_performance(patients)
    _plot_model_costs(costs)
    _plot_selection_diagnostics()
    _plot_event_error_breakdowns()
    print(f"Pooled OOF summary: {len(oof)} model/threshold variants, {len(expected_ids)} unique windows each")
    print(result_dir)


if __name__ == "__main__":
    main()
