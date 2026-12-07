"""Build Task 10 P0 evidence from immutable D1-D14 outputs and D15 summaries."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fog_detection.evaluation import binary_metrics

ROOT = Path(__file__).resolve().parents[1]
ADV = ROOT / "artifacts/results/advanced"
FINAL = ROOT / "artifacts/results/final_research"
FIG = ROOT / "artifacts/figures/final_research"
SUMMARY = ADV / "summary"
METRICS = ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "average_precision", "balanced_accuracy")


def _sensor_details(model: str) -> tuple[int, int]:
    if not model.startswith("D12_sensor_ablation/"):
        return 4, 24
    config = model.split("/")[1]
    channels = {
        "S1_all_24": (4, 24), "S2_both_ankles_12": (2, 12), "S3_left_ankle_6": (1, 6),
        "S4_right_ankle_6": (1, 6), "S5_left_ankle_gyro_3": (1, 3), "S6_right_ankle_gyro_3": (1, 3),
        "S7_all_accelerometers_12": (4, 12), "S8_all_gyroscopes_12": (4, 12),
    }
    return channels.get(config, (4, 24))


def build_model_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled = pd.read_csv(SUMMARY / "pooled_oof_metrics.csv")
    folds = pd.read_csv(SUMMARY / "fold_metrics.csv")
    costs = pd.read_csv(SUMMARY / "model_costs.csv")
    if len(pooled) != 66 or pooled.model.nunique() != 66:
        raise AssertionError(f"Expected exactly 66 pooled variants, found {len(pooled)} rows / {pooled.model.nunique()} models")
    per_fold = folds.groupby("model", sort=False).agg(
        fold_count=("fold", "nunique"), **{f"{m}_fold_mean": (m, "mean") for m in METRICS},
        **{f"{m}_fold_std": (m, "std") for m in METRICS},
    ).reset_index()
    if not (per_fold.fold_count == 5).all() or len(folds) != 330:
        raise AssertionError("D1-D14 fold table must contain five folds for every one of 66 variants")

    cost_model = costs.groupby("model", as_index=False).agg(
        training_seconds_mean=("training_seconds", "mean"),
        search_training_seconds_mean=("search_training_seconds", "mean"),
        measured_training_compute_seconds_mean=("measured_training_compute_seconds", "mean"),
        inference_seconds_mean=("inference_seconds", "mean"),
        model_bytes_mean=("model_bytes", "mean"), parameter_count=("parameter_count", "mean"),
        feature_count=("feature_count", "mean"),
    )
    # Cost runs are recorded for optimized/postprocessed variants. Share a stage's
    # measured model cost with its fixed-threshold OOF row without duplicating fits.
    cost_model["cost_stage"] = cost_model.model.str.rsplit("::", n=1).str[0]
    costs_by_stage = cost_model.drop(columns="model").drop_duplicates("cost_stage")
    result = pooled.merge(per_fold, on="model", validate="one_to_one")
    result["cost_stage"] = result.model.str.rsplit("::", n=1).str[0]
    result = result.merge(costs_by_stage, on="cost_stage", how="left", validate="many_to_one")
    result["family"] = result.model.str.split("/").str[0]
    result["variant"] = result.model.str.rsplit("::", n=1).str[-1]
    result["physical_imu_count"], result["sensor_channel_count"] = zip(*result.model.map(_sensor_details))
    result["feature_or_parameter_count"] = result.parameter_count.fillna(result.feature_count)
    result["feature_or_parameter_type"] = np.where(result.parameter_count.notna(), "parameters", "features")
    result = result.sort_values("model", kind="stable").reset_index(drop=True)
    result.to_csv(FINAL / "D1-D14-complete-metrics.csv", index=False)
    fold_table = folds.sort_values(["model", "fold"], kind="stable")
    fold_table.to_csv(FINAL / "D1-D14-fold-metrics.csv", index=False)

    base = result.set_index("model")
    delta_rows = []
    for model in result.model:
        if model.endswith("::fixed_050"):
            optimized = model.rsplit("::", 1)[0] + "::optimized"
            if optimized in base.index:
                delta_rows.append({"fixed_model": model, "optimized_model": optimized, **{f"delta_{m}": base.loc[optimized, m] - base.loc[model, m] for m in METRICS}})
    pairs = [("D13_temporal/D3_1D_CNN::postprocessed", "D4_threshold/D3_1D_CNN::optimized"),
             ("D13_temporal/D5_RF_optimized::postprocessed", "D5_rf_optimization::optimized")]
    for candidate, reference in pairs:
        if candidate in base.index and reference in base.index:
            delta_rows.append({"fixed_model": reference, "optimized_model": candidate, **{f"delta_{m}": base.loc[candidate, m] - base.loc[reference, m] for m in METRICS}})
    pd.DataFrame(delta_rows).to_csv(FINAL / "D1-D14-optimization-deltas.csv", index=False)
    return result, fold_table


def build_mrmr_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows, ranks, selected_by_fold = [], [], {}
    for fold in range(1, 6):
        config = json.loads((ADV / "D6_feature_count" / f"fold_{fold}.json").read_text())
        ranking_doc = json.loads((ADV / "D6_mrmr" / "rankings" / f"fold_{fold}.json").read_text())
        selected = config.get("selected_features", [])
        selected_by_fold[fold] = set(selected)
        fold_rows.append({"fold": fold, "selected_k": config.get("selected_k"), "selected_feature_count": len(selected), "selected_features": ";".join(selected)})
        for item in ranking_doc.get("ranking", []):
            ranks.append({"fold": fold, **{key: item[key] for key in ("rank", "feature", "mrmr_mid_score", "mutual_information_target", "mean_redundancy") if key in item}})
    fold_table = pd.DataFrame(fold_rows)
    rank_table = pd.DataFrame(ranks)
    fold_table.to_csv(FINAL / "mrmr-selected-counts-by-fold.csv", index=False)
    rank_table.to_csv(FINAL / "mrmr-feature-rankings.csv", index=False)
    selected_ranks = rank_table[
        rank_table.apply(lambda row: row.feature in selected_by_fold[int(row.fold)], axis=1)
    ]
    freq = selected_ranks.groupby("feature", as_index=False).agg(
        selection_frequency=("fold", "nunique"), mean_rank=("rank", "mean"),
        mean_mid_score=("mrmr_mid_score", "mean"),
    )
    freq = freq.sort_values(["selection_frequency", "mean_rank", "feature"], ascending=[False, True, True])
    freq.to_csv(FINAL / "mrmr-feature-frequency.csv", index=False)
    return fold_table, freq


def build_bootstrap() -> pd.DataFrame:
    source = SUMMARY / "oof_predictions.csv"
    frame = pd.read_csv(source)
    required = {"model", "window_id", "subject_id", "true_label", "probability", "predicted_label"}
    if not required.issubset(frame.columns):
        raise AssertionError(f"OOF predictions missing columns: {sorted(required - set(frame.columns))}")
    pairs = [
        ("D11_ensemble/RF_XGBoost_CNN::optimized", "D4_threshold/D3_1D_CNN::fixed_050", "ensemble_vs_D3_baseline_CNN"),
        ("D11_ensemble/RF_XGBoost_CNN::optimized", "D7_cnn_optimization::optimized", "ensemble_vs_D7_optimized_CNN"),
    ]
    rng = np.random.default_rng(42)
    rows = []
    for candidate, reference, comparison in pairs:
        a = frame.loc[frame.model == candidate].sort_values("window_id", kind="stable").reset_index(drop=True)
        b = frame.loc[frame.model == reference].sort_values("window_id", kind="stable").reset_index(drop=True)
        if (
            len(a) != 8988
            or len(b) != 8988
            or a.window_id.duplicated().any()
            or b.window_id.duplicated().any()
            or not np.array_equal(a.window_id, b.window_id)
            or not np.array_equal(a.true_label, b.true_label)
            or not np.array_equal(a.subject_id, b.subject_id)
        ):
            raise AssertionError(f"Bootstrap pair does not share the exact 8,988 windows: {candidate} vs {reference}")
        subjects = np.sort(a.subject_id.unique())
        by_subject = {subject: np.flatnonzero(a.subject_id.to_numpy() == subject) for subject in subjects}
        deltas = {"f1": [], "average_precision": [], "recall_sensitivity": []}
        for _ in range(1000):
            sampled_subjects = rng.choice(subjects, size=len(subjects), replace=True)
            idx = np.concatenate([by_subject[s] for s in sampled_subjects])
            ma = binary_metrics(a.true_label.to_numpy()[idx], a.predicted_label.to_numpy()[idx], a.probability.to_numpy()[idx])
            mb = binary_metrics(b.true_label.to_numpy()[idx], b.predicted_label.to_numpy()[idx], b.probability.to_numpy()[idx])
            for metric in deltas:
                if ma[metric] is not None and mb[metric] is not None:
                    deltas[metric].append(ma[metric] - mb[metric])
        for metric, values in deltas.items():
            rows.append({"comparison": comparison, "candidate": candidate, "reference": reference, "metric": metric,
                         "replicates": len(values), "seed": 42, "patients": len(subjects), "mean_delta": float(np.mean(values)),
                         "ci_2_5": float(np.percentile(values, 2.5)), "ci_97_5": float(np.percentile(values, 97.5)),
                         "resampling_unit": "patient", "interpretation": "conditional on fixed OOF predictions; exploratory"})
    result = pd.DataFrame(rows)
    result.to_csv(FINAL / "paired-patient-bootstrap.csv", index=False)
    protocol = {"method": "paired cluster bootstrap of OOF predictions", "unit": "subject_id", "seed": 42, "requested_replicates": 1000,
                "patients": int(frame.subject_id.nunique()), "windows_per_model": 8988, "ci": "percentile 95%", "conditional_on": "fixed out-of-fold predictions",
                "status": "exploratory; test folds and many variants were already inspected"}
    (FINAL / "bootstrap-protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return result


def build_validation_selection() -> pd.DataFrame:
    candidates = [
        ("D1 baseline RF", "D4_threshold/D1_RF_all_features"),
        ("D2 RF + mRMR", "D4_threshold/D2_RF_mRMR"),
        ("D3 baseline CNN", "D4_threshold/D3_1D_CNN"),
        ("Optimized RF", "D5_rf_optimization"),
        ("Optimized CNN", "D7_cnn_optimization"),
        ("Multi-Scale CNN", "D8_multiscale_cnn"),
        ("XGBoost", "D10_xgboost/all_features"),
        ("RF + XGBoost + CNN", "D11_ensemble/RF_XGBoost_CNN"),
    ]
    rows = []
    for fold in range(1, 6):
        val_scores, test_frames = [], {}
        for label, stage in candidates:
            val_path = ADV / stage / f"fold_{fold}_validation.csv"
            test_path = ADV / stage / f"fold_{fold}_test.csv"
            if not val_path.exists() or not test_path.exists():
                continue
            val = pd.read_csv(val_path)
            pred_col = "pred_optimized" if "pred_optimized" in val else "pred_fixed_050"
            val_score = binary_metrics(val.true_label, val[pred_col], val.probability)["f1"]
            val_scores.append((float(val_score), label, stage))
            test_frames[stage] = pd.read_csv(test_path)
        if not val_scores:
            raise AssertionError(f"No validation candidates for fold {fold}")
        # Stable lexical tie-break; selection uses validation F1 only.
        score, label, stage = max(val_scores, key=lambda item: (item[0], item[1]))
        test = test_frames[stage]
        test_pred_col = "pred_optimized" if "pred_optimized" in test else "pred_fixed_050"
        metrics = binary_metrics(test.true_label, test[test_pred_col], test.probability)
        test_best = max((binary_metrics(test_frames[s].true_label, test_frames[s]["pred_optimized" if "pred_optimized" in test_frames[s] else "pred_fixed_050"], test_frames[s].probability)["f1"], name)
                        for name, s in [(x[1], x[2]) for x in val_scores])
        rows.append({"fold": fold, "selected_by_validation": label, "selected_validation_f1": score,
                     "selected_test_f1": metrics["f1"], "selected_test_average_precision": metrics["average_precision"],
                     "selected_test_sensitivity": metrics["recall_sensitivity"], "outer_test_best_f1_for_context_only": test_best[0],
                     "outer_test_best_family_for_context_only_not_used_for_selection": test_best[1],
                     "selection_rule": "max validation F1 among fixed candidate families; lexical tie-break"})
    result = pd.DataFrame(rows)
    result.to_csv(FINAL / "validation-only-foldwise-model-selection.csv", index=False)
    return result


def _savefig(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_figures(metrics: pd.DataFrame, bootstrap: pd.DataFrame) -> None:
    # Selected comparison is predeclared by model family; all 66 results remain in CSV.
    selected = [
        ("D1 baseline RF", "D4_threshold/D1_RF_all_features::fixed_050"),
        ("D2 RF + mRMR", "D4_threshold/D2_RF_mRMR::fixed_050"),
        ("D3 baseline CNN", "D4_threshold/D3_1D_CNN::fixed_050"),
        ("Optimized RF", "D5_rf_optimization::optimized"),
        ("Optimized CNN", "D7_cnn_optimization::optimized"),
        ("Multi-Scale CNN", "D8_multiscale_cnn::optimized"),
        ("XGBoost", "D10_xgboost/all_features::optimized"),
        ("RF + XGBoost + CNN", "D11_ensemble/RF_XGBoost_CNN::optimized"),
    ]
    indexed = metrics.set_index("model")
    chosen = [(name, indexed.loc[key]) for name, key in selected if key in indexed.index]
    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(chosen)); width = .20
    for offset, metric, label in [(-1.5, "f1", "F1"), (-.5, "average_precision", "AP"), (.5, "recall_sensitivity", "Sensitivity"), (1.5, "specificity", "Specificity")]:
        ax.bar(x + offset * width, [row[metric] for _, row in chosen], width, label=label)
    ax.set_xticks(x, [name for name, _ in chosen], rotation=32, ha="right")
    ax.set_ylim(0, 1); ax.set_ylabel("Pooled OOF score"); ax.set_title("Preselected D1–D14 model-family comparison")
    ax.legend(ncol=4); _savefig(fig, "model-family-comparison.png")

    primary = pd.DataFrame(chosen, columns=["name", "row"])
    fig, ax = plt.subplots(figsize=(8, 6))
    channels = primary["row"].map(lambda row: row["sensor_channel_count"])
    f1_values = primary["row"].map(lambda row: row["f1"])
    imu_counts = primary["row"].map(lambda row: row["physical_imu_count"])
    ap_values = primary["row"].map(lambda row: row["average_precision"])
    ax.scatter(channels, f1_values, s=40 + imu_counts * 22, c=ap_values, cmap="viridis", edgecolor="black")
    for _, r in primary.iterrows(): ax.annotate(r["name"], (r["row"]["sensor_channel_count"], r["row"]["f1"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set(xlabel="Sensor channels", ylabel="F1", title="Model complexity and pooled OOF F1"); _savefig(fig, "model-complexity-performance.png")

    if not bootstrap.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        labels, ys, lows, highs = [], [], [], []
        for _, row in bootstrap.iterrows():
            labels.append(f"{row.comparison.replace('_', ' ')}\n{row.metric}"); ys.append(row.mean_delta); lows.append(row.mean_delta - row.ci_2_5); highs.append(row.ci_97_5 - row.mean_delta)
        y = np.arange(len(labels)); ax.errorbar(ys, y, xerr=[lows, highs], fmt="o", capsize=3); ax.axvline(0, color="gray", linestyle="--")
        ax.set_yticks(y, labels, fontsize=8); ax.set_xlabel("Paired patient-bootstrap difference (ensemble − reference)")
        ax.set_title("95% percentile intervals; conditional on fixed OOF predictions"); _savefig(fig, "paired-bootstrap-intervals.png")

    d14 = pd.read_csv(ADV / "D14_event_level/event_metrics.csv")
    fig, ax = plt.subplots(figsize=(8, 5)); x = np.arange(len(d14)); width = .25
    ax.bar(x - width, d14.event_precision, width, label="Event precision"); ax.bar(x, d14.event_recall, width, label="Event recall"); ax.bar(x + width, d14.event_f1, width, label="Event F1")
    ax.set_xticks(x, d14.model, rotation=24, ha="right"); ax.set_ylim(0, 1); ax.set_ylabel("Event-level score"); ax.set_title("D14 event-level performance on 78 evaluable events"); ax.legend()
    _savefig(fig, "event-level-comparison.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(metrics.specificity, metrics.recall_sensitivity, c=metrics.f1, cmap="plasma", s=26, alpha=.8)
    ax.set(xlabel="Specificity", ylabel="Sensitivity", title="Sensitivity–specificity balance across all 66 variants", xlim=(0, 1), ylim=(0, 1))
    fig.colorbar(ax.collections[0], ax=ax, label="F1"); _savefig(fig, "sensitivity-specificity-balance.png")

    d15_path = FINAL / "D15-sensor-coverage.csv"
    if d15_path.exists():
        d15 = pd.read_csv(d15_path)
        fig, ax = plt.subplots(figsize=(10, 5)); ax.bar(d15.configuration, d15.valid_window_count, color="#4472C4")
        ax.axhline(8988, color="#C0504D", linestyle="--", label="Shared baseline window count")
        ax.set_ylabel("Valid windows"); ax.set_title("D15 coverage on the fixed raw-record grid"); ax.tick_params(axis="x", rotation=28); ax.legend()
        _savefig(fig, "sensor-window-coverage.png")
        fig, ax = plt.subplots(figsize=(9, 5)); ax.scatter(d15.channel_count, d15.mean_event_coverage_fraction, c=d15.valid_window_count, cmap="viridis", s=60)
        for _, row in d15.iterrows(): ax.annotate(row.configuration, (row.channel_count, row.mean_event_coverage_fraction), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set(xlabel="Available channels", ylabel="Mean raw FoG event coverage", ylim=(0, 1.05), title="D15 sensor coverage and event support")
        _savefig(fig, "sensor-channel-event-coverage.png")

    # Explicitly a method schematic, not an evaluated D17 result.
    fig, ax = plt.subplots(figsize=(10, 4)); ax.axis("off")
    boxes = [(0.03, .62, .18, .2, "Left ankle CNN"), (.03, .36, .18, .2, "Right ankle CNN"), (.03, .10, .18, .2, "Back / wrist CNNs"), (.38, .42, .22, .24, "Availability mask\n+ validation weights"), (.75, .42, .20, .24, "Normalized soft vote\n(or abstain)")]
    for x0, y0, w, h, label in boxes:
        ax.add_patch(plt.Rectangle((x0, y0), w, h, facecolor="#E9EFF7", edgecolor="#355C8A", linewidth=1.5)); ax.text(x0+w/2, y0+h/2, label, ha="center", va="center", fontsize=9)
    for y0 in (.72, .46, .20): ax.annotate("", xy=(.38, .54), xytext=(.21, y0), arrowprops={"arrowstyle": "->", "color": "#555"})
    ax.annotate("", xy=(.75, .54), xytext=(.60, .54), arrowprops={"arrowstyle": "->", "color": "#555"})
    ax.text(.5, .02, "Protocol schematic only — D16–D18 were not trained/evaluated in this run.", ha="center", fontsize=9, color="#8B0000")
    _savefig(fig, "adaptive-fusion-protocol-schematic.png")


def build_config_summary() -> None:
    config = json.loads((ADV / "experiment_config.json").read_text())
    keep = ["seed", "outer_folds", "window_count", "feature_count", "feature_names", "channels", "thresholds", "threshold_tie_break", "D5_rf_candidates", "D6_feature_counts", "D7_cnn_candidates", "D7_training", "D8_multiscale", "D9_losses", "D9_training", "D10_xgboost_candidates", "D11_ensemble_weight_grid", "D12_sensor_configs", "D13_temporal_candidates", "D14_event_matching"]
    clean = {key: config[key] for key in keep if key in config}
    clean["exploratory_status"] = "Outer test folds had been inspected; results are not independent confirmation."
    (FINAL / "D1-D14-config-summary.json").write_text(json.dumps(clean, indent=2) + "\n")


def main() -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    metrics, _ = build_model_tables()
    build_mrmr_tables()
    bootstrap = build_bootstrap()
    build_validation_selection()
    build_config_summary()
    build_figures(metrics, bootstrap)
    print(f"Built P0 tables/figures under {FINAL} and {FIG}; 66 variants, 330 fold rows.")


if __name__ == "__main__":
    main()
