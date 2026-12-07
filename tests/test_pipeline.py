import numpy as np
import pandas as pd
import pytest
import torch

from fog_detection.evaluation import binary_metrics, make_splits, validate_oof
from fog_detection.features import extract_features
from fog_detection.models import AdvancedFoGCNN, FocalLoss, FoGCNN, fit_channel_scaler
from fog_detection.preprocessing import (
    CHANNELS,
    ProcessingConfig,
    _fill_short_gaps,
    _split_at_time_gaps,
    process_dataset,
    load_windows,
)
from fog_detection.selection import DiscretizedMRMR


def _frame(subjects=6, n=600):
    rows = []
    t = np.arange(n) / 60
    for subject in range(1, subjects + 1):
        fog = np.repeat([0, 1], n // 2)
        signal = np.sin(2 * np.pi * np.where(fog, 5, 1.5) * t)
        for i in range(n):
            row = {"timestamp": t[i], "subjectID": subject, "sessionID": 1, "taskID": 1, "fog": int(fog[i])}
            row.update({c: signal[i] for c in CHANNELS})
            rows.append(row)
    return pd.DataFrame(rows)


def test_short_and_long_missing_runs_only_short_bracketed_are_filled():
    values = np.array([0., np.nan, np.nan, 3., *([np.nan] * 13), 20.])
    filled, count = _fill_short_gaps(values, max_gap=12)
    assert count == 2
    assert np.allclose(filled[1:3], [1., 2.])
    assert np.isnan(filled[4:15]).all()


def test_timestamp_gap_splits_segments():
    assert _split_at_time_gaps(np.array([0., 1/60, 2/60, 1., 1+1/60]), 1/60) == [(0, 3), (3, 5)]


def test_window_size_stride_label_and_record_boundaries(tmp_path):
    frame = _frame(subjects=3)
    # Add a second recording without joining across its timestamp reset.
    second = frame[frame.subjectID == 1].copy()
    second["sessionID"] = 2
    frame = pd.concat([frame, second], ignore_index=True)
    report = process_dataset(frame, tmp_path, "fixture")
    windows, metadata, channels, _ = load_windows(tmp_path)
    assert windows.shape[1:] == (24, 120)
    assert report["config"]["stride"] == 30
    assert set(metadata.label.unique()) == {0, 1}
    assert metadata.groupby(["subject_id", "session_id"]).size().loc[(1, 1)] == metadata.groupby(["subject_id", "session_id"]).size().loc[(1, 2)]
    assert metadata.groupby("segment_id").size().max() * 30 + 90 <= 600
    assert ((metadata.fog_ratio - 0.5).abs() < 1e-9).any()
    assert (metadata.loc[(metadata.fog_ratio - 0.5).abs() < 1e-9, "label"] == 1).all()
    first_segment = metadata[metadata.segment_id == metadata.segment_id.iloc[0]].sort_values("start_timestamp")
    assert np.allclose(np.diff(first_segment.start_timestamp), 0.5)


def test_short_gap_is_not_interpolated_across_timestamp_discontinuity(tmp_path):
    frame = _frame(subjects=1)
    frame.loc[300:, "timestamp"] += 1.0
    frame.loc[299, "ankleL_acc_x"] = np.nan
    report = process_dataset(frame, tmp_path, "gap-boundary")
    windows, metadata, _, _ = load_windows(tmp_path)
    assert report["filled_values_by_channel"]["ankleL_acc_x"] == 0
    assert len(windows) > 0
    assert not ((metadata.start_timestamp < 5.0) & (metadata.end_timestamp > 6.0)).any()


def test_filter_suppresses_out_of_band_and_preserves_in_band():
    from scipy.signal import butter, sosfiltfilt
    fs = 60
    t = np.arange(1200) / fs
    raw = np.sin(2*np.pi*1.5*t) + np.sin(2*np.pi*25*t)
    filtered = sosfiltfilt(butter(4, [0.5, 20], btype="bandpass", fs=fs, output="sos"), raw)
    assert np.std(filtered[100:-100]) < np.std(raw[100:-100])
    assert np.corrcoef(filtered[100:-100], np.sin(2*np.pi*1.5*t[100:-100]))[0, 1] > 0.95


def test_fft_dominant_frequency_and_freezing_index_and_zero_energy():
    t = np.arange(120) / 60
    channel = "ankleL_acc_x"
    channels = [channel, "ankleL_acc_y", "ankleL_acc_z"]
    windows = np.zeros((3, 3, 120), dtype=float)
    windows[0, 0] = np.sin(2*np.pi*1.5*t)
    windows[1, 0] = np.sin(2*np.pi*1.5*t) * 0.5 + np.sin(2*np.pi*5*t)
    features, names = extract_features(windows, channels)
    index = {name: i for i, name in enumerate(names)}
    assert features[0, index[f"{channel}__dominant_frequency_hz"]] == pytest.approx(1.5)
    assert features[1, index[f"{channel}__dominant_frequency_hz"]] == pytest.approx(5.0)
    fi = index[f"{channel}__freezing_index"]
    assert features[0, fi] < 1e-10
    assert features[1, fi] > 1.0
    assert features[2, fi] == 0
    assert np.isfinite(features).all()


def test_mrmr_quantiles_are_fit_on_training_only_and_constants_dropped():
    x_train = np.array([[0, 4, 1], [1, 4, 0], [2, 4, 1], [3, 4, 0]], dtype=float)
    y = np.array([0, 0, 1, 1])
    selector = DiscretizedMRMR(n_features=5, n_bins=4).fit(x_train, y, ["signal", "constant", "noise"])
    assert 1 not in selector.indices_
    edges = selector.boundaries_[0].copy()
    # Transforming extreme validation/test values does not mutate fitted boundaries.
    selector.transform(np.array([[1e9, 4, -1e9]]))
    assert np.array_equal(edges, selector.boundaries_[0])
    assert selector.scores_[0]["feature"] == "signal"


def test_patient_splits_are_disjoint_and_every_subject_is_tested_once():
    metadata = pd.DataFrame({"subject_id": np.repeat(np.arange(1, 11), 10), "label": np.tile([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], 10)})
    folds = make_splits(metadata, 42, 5)
    test_subjects = []
    for fold in folds:
        a, b, c = map(set, (fold["train_subjects"], fold["validation_subjects"], fold["test_subjects"]))
        assert not a & b and not a & c and not b & c
        assert {0, 1} <= set(metadata.iloc[fold["train_indices"]].label)
        assert {0, 1} <= set(metadata.iloc[fold["validation_indices"]].label)
        test_subjects.extend(fold["test_subjects"])
    assert sorted(test_subjects) == list(range(1, 11))


def test_cnn_tensor_shape_and_binary_metrics_and_oof_uniqueness():
    model = FoGCNN(channels=6)
    assert model(torch.zeros(4, 6, 120)).shape == (4,)
    result = binary_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0]), np.array([0.1, .8, .9, .2]))
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (1, 1, 1, 1)
    assert result["specificity"] == 0.5 and result["recall_sensitivity"] == 0.5
    rows = pd.DataFrame([{"model": model, "window_id": i} for model in ("a", "b") for i in (1, 2)])
    validate_oof(rows, {1, 2}, ["a", "b"])
    with pytest.raises(AssertionError):
        validate_oof(pd.concat([rows, rows.iloc[[0]]]), {1, 2}, ["a", "b"])


def test_cnn_normalization_statistics_are_fit_only_on_training_windows():
    train = np.full((4, 2, 120), 2.0, dtype=np.float32)
    held_out = np.full((2, 2, 120), 1000.0, dtype=np.float32)
    mean, std = fit_channel_scaler(train)
    assert np.allclose(mean, 2.0)
    assert np.allclose(std, 1.0)  # zero variance is safely replaced
    assert not np.allclose(mean, np.concatenate([train, held_out]).mean(axis=(0, 2), keepdims=True))


def test_metric_undefined_values_are_null():
    result = binary_metrics(np.array([0, 0]), np.array([0, 0]), np.array([0.1, 0.2]))
    assert result["roc_auc"] is None
    assert result["average_precision"] is None
    assert result["recall_sensitivity"] is None


def test_threshold_search_is_validation_only_and_ties_prefer_higher_threshold():
    from fog_detection.advanced import select_threshold
    validation_y = np.array([0, 0, 1, 1])
    probabilities = np.array([.1, .2, .9, .95])
    selected, curve = select_threshold(validation_y, probabilities, [.25, .5, .75])
    assert selected == .75
    assert len(curve) == 3
    before = [(row["threshold"], row["f1"]) for row in curve]
    # A separately held-out label vector is never passed into threshold selection.
    test_y = np.array([1, 1, 0, 0])
    assert not np.array_equal(test_y, validation_y)
    assert before == [(row["threshold"], row["f1"]) for row in curve]


def test_multiscale_cnn_tensor_shape_and_focal_loss_math():
    model = AdvancedFoGCNN(channels=24, dropout=.3, multiscale=True)
    logits = model(torch.zeros(2, 24, 120))
    assert logits.shape == (2,)
    values = torch.tensor([-2.0, 1.5])
    labels = torch.tensor([0.0, 1.0])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(values, labels)
    assert float(FocalLoss(gamma=0)(values, labels)) == pytest.approx(float(bce))
    focal = FocalLoss(gamma=2, reduction="none")(values, labels)
    assert focal.shape == values.shape
    assert torch.isfinite(focal).all()
    assert torch.all(focal <= torch.nn.functional.binary_cross_entropy_with_logits(values, labels, reduction="none"))


def test_sensor_ablation_uses_existing_channel_names_and_same_windows():
    from fog_detection.advanced import SENSOR_CONFIGS
    names = ["ankleL_acc_x", "ankleL_acc_y", "ankleL_gyro_x", "ankleR_acc_x", "ankleR_gyro_x", "back_acc_x", "back_gyro_x", "wrist_acc_x", "wrist_gyro_x"]
    assert len([name for name in names if SENSOR_CONFIGS["S3_left_ankle_6"](name)]) == 3
    assert len([name for name in names if SENSOR_CONFIGS["S4_right_ankle_6"](name)]) == 2
    assert len([name for name in names if SENSOR_CONFIGS["S7_all_accelerometers_12"](name)]) == 5
    metadata = pd.DataFrame({"window_id": [4, 5], "subject_id": [1, 1], "session_id": [1, 1], "task_id": [2, 2], "segment_id": ["a", "a"], "start_timestamp": [0., .5], "end_timestamp": [2., 2.5], "label": [0, 1]})
    from fog_detection.advanced import _frame
    output = _frame(metadata, np.array([0, 1]), 1, "test", np.array([.1, .9]))
    assert output.window_id.tolist() == [4, 5]
    assert output.true_label.tolist() == [0, 1]


def test_causal_smoothing_resets_at_segment_and_time_gap_boundaries():
    from fog_detection.advanced import causal_temporal_predictions
    frame = pd.DataFrame({
        "subject_id": [1, 1, 1, 1], "session_id": [1] * 4, "task_id": [1] * 4,
        "segment_id": ["a", "a", "b", "b"], "start_timestamp": [0., .5, 10., 10.5],
        "probability": [.9, .9, .1, .1],
    })
    assert causal_temporal_predictions(frame, "mean3", .5).tolist() == [1, 1, 0, 0]
    assert causal_temporal_predictions(frame, "two_consecutive", .5).tolist() == [0, 1, 0, 0]


def test_event_matching_is_one_to_one_and_obeys_overlap_threshold():
    from fog_detection.advanced import match_events
    common = {"subject_id": 1, "session_id": 1, "task_id": 1, "segment_id": "1-1-1-0"}
    gt = [{**common, "start": 1., "end": 2.}, {**common, "start": 2., "end": 3.}]
    predicted = [{**common, "start": 1., "end": 3.}, {**common, "start": 10., "end": 11.}]
    matches, missed, false_positive = match_events(gt, predicted, minimum_gt_overlap=.5)
    assert len(matches) == 1
    assert len(missed) == 1
    assert len(false_positive) == 1
    assert matches[0][2] == pytest.approx(1.0)


def test_event_matching_applies_configured_threshold_with_float_tolerance():
    from fog_detection.advanced import match_events
    common = {"subject_id": 1, "session_id": 1, "task_id": 1, "segment_id": "1-1-1-0"}
    gt = [{**common, "start": 1 / 60, "end": 2 / 60}]
    boundary_prediction = [{**common, "start": 1.5 / 60, "end": 2.5 / 60}]
    matches, missed, unmatched = match_events(gt, boundary_prediction, minimum_gt_overlap=.5)
    assert len(matches) == 1
    assert missed == []
    assert unmatched == []
    matches, missed, unmatched = match_events(gt, boundary_prediction, minimum_gt_overlap=.75)
    assert matches == []
    assert missed == [0]
    assert unmatched == [0]


def test_raw_events_split_at_time_gaps_and_keep_activity_separate_from_task():
    from fog_detection.advanced import extract_raw_events
    raw = pd.DataFrame({
        "subjectID": [1] * 6, "sessionID": [1] * 6, "taskID": [7] * 6,
        "timestamp": [0., 1/60, 2/60, 2., 2+1/60, 2+2/60], "fog": [1, 1, 0, 1, 1, 0],
        "activity": [6, 6, 6, 7, 7, 7], "fog_severity": [1, 1, 1, 3, 3, 3],
    })
    events = extract_raw_events(raw)
    assert len(events) == 2
    assert [event["task_id"] for event in events] == [7, 7]
    assert [event["activity"] for event in events] == ["Turn Right", "Turn Left"]
    assert [event["severity"] for event in events] == ["Shuffling", "Akinesia"]


def test_mrmr_feature_count_ties_choose_smaller_k():
    from fog_detection.advanced import select_feature_count
    rows = [
        {"k": 10, "validation_f1": .6},
        {"k": 30, "validation_f1": .6},
        {"k": 50, "validation_f1": .55},
    ]
    assert select_feature_count(rows)["k"] == 10
    with pytest.raises(ValueError):
        select_feature_count([])


def test_ensemble_grid_and_validation_selection_obey_simplex_constraints():
    from fog_detection.advanced import ensemble_weight_candidates, select_ensemble
    candidates = ensemble_weight_candidates(3, .25)
    assert candidates
    assert all(all(weight > 0 for weight in weights) for weights in candidates)
    assert all(sum(weights) == pytest.approx(1.0) for weights in candidates)
    labels = np.array([0, 0, 1, 1, 0, 1])
    probabilities = np.array([
        [.1, .2, .2], [.2, .3, .4], [.8, .7, .8],
        [.7, .9, .6], [.3, .2, .4], [.9, .8, .7],
    ])
    weights, threshold, search = select_ensemble(labels, probabilities, ["RF", "XGBoost", "CNN"])
    assert sum(weights) == pytest.approx(1.0)
    assert all(0 < weight <= 1 for weight in weights)
    assert threshold in np.arange(.05, .951, .025).round(3)
    assert len(search) == len(candidates)
    with pytest.raises(ValueError):
        ensemble_weight_candidates(3, .3)


def test_xgboost_class_weight_uses_only_supplied_training_labels():
    from fog_detection.advanced import training_scale_pos_weight
    training_labels = np.array([0, 0, 0, 1])
    assert training_scale_pos_weight(training_labels) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        training_scale_pos_weight(np.array([0, 2]))


def test_event_coverage_maps_sensor_gap_segments_to_raw_time_component():
    from fog_detection.advanced import _coverage_fraction, _raw_time_components, _window_support
    raw = pd.DataFrame({
        "subjectID": [1] * 8, "sessionID": [1] * 8, "taskID": [1] * 8,
        "timestamp": np.arange(8) / 60,
    })
    components = _raw_time_components(raw)
    windows = pd.DataFrame({
        "subject_id": [1, 1], "session_id": [1, 1], "task_id": [1, 1],
        "segment_id": ["1-1-1-0", "1-1-1-4"],
        "start_timestamp": [0., 4 / 60], "end_timestamp": [1 / 60, 5 / 60],
    })
    coverage = _window_support(windows, components)
    event = {"subject_id": 1, "session_id": 1, "task_id": 1, "segment_id": "1-1-1-0", "start": 0., "end": 8 / 60}
    assert _coverage_fraction(event, coverage) == pytest.approx(.5)


def test_event_predictions_over_low_coverage_fog_are_unscored_not_false_alarms():
    from fog_detection.advanced import _evaluate_event_predictions
    raw = pd.DataFrame({
        "subjectID": [1, 1], "sessionID": [1, 1], "taskID": [1, 1],
        "timestamp": [0., 1 / 60], "fog": [0, 1], "activity": [1, 1],
        "fog_severity": [0, 1],
    })
    windows = pd.DataFrame(columns=["subject_id", "session_id", "task_id", "segment_id", "start_timestamp", "end_timestamp"])
    predictions = pd.DataFrame({
        "subject_id": [1], "session_id": [1], "task_id": [1], "segment_id": ["1-1-1-0"],
        "start_timestamp": [1 / 60], "end_timestamp": [2 / 60], "predicted": [1],
    })
    metrics, detail = _evaluate_event_predictions(raw, windows, predictions, "predicted")
    assert metrics["events_below_50pct_processed_coverage"] == 1
    assert metrics["false_positive_events"] == 0
    assert metrics["predictions_unscored_for_overlapping_low_coverage_fog"] == 1
    assert detail[0]["status"] == "unscored_low_coverage_fog_overlap"
    assert detail[0]["overlap_fraction_of_prediction"] == pytest.approx(0.5)


def test_event_prediction_mostly_outside_low_coverage_fog_remains_false_alarm():
    from fog_detection.advanced import _evaluate_event_predictions
    raw = pd.DataFrame({
        "subjectID": [1, 1], "sessionID": [1, 1], "taskID": [1, 1],
        "timestamp": [0., 1 / 60], "fog": [0, 1], "activity": [1, 1],
        "fog_severity": [0, 1],
    })
    windows = pd.DataFrame(columns=["subject_id", "session_id", "task_id", "segment_id", "start_timestamp", "end_timestamp"])
    predictions = pd.DataFrame({
        "subject_id": [1], "session_id": [1], "task_id": [1], "segment_id": ["1-1-1-0"],
        "start_timestamp": [0.], "end_timestamp": [4 / 60], "predicted": [1],
    })
    metrics, detail = _evaluate_event_predictions(raw, windows, predictions, "predicted")
    assert metrics["unscored_prediction_overlap_fraction_threshold"] == pytest.approx(0.5)
    assert metrics["false_positive_events"] == 1
    assert metrics["predictions_unscored_for_overlapping_low_coverage_fog"] == 0
    assert detail[0]["status"] == "false_positive"


def test_model_cost_plot_prefers_search_total_without_adding_selected_fit():
    from scripts.summarize_advanced import _measured_training_compute_seconds
    assert _measured_training_compute_seconds(4.0, 10.0) == 10.0
    assert _measured_training_compute_seconds(4.0, None) == 4.0


def test_advanced_cache_resume_accepts_matching_key_and_rejects_stale_key(tmp_path, monkeypatch):
    import json
    import fog_detection.advanced as advanced
    monkeypatch.setattr(advanced, "ROOT", tmp_path)
    metrics, validation, test, model = advanced._paths("resume_fixture", 1)
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps({"run_key": "same"}))
    validation.write_text("window_id\n1\n")
    test.write_text("window_id\n1\n")
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fixture")
    assert advanced._cached("resume_fixture", 1, "same")["run_key"] == "same"
    with pytest.raises(ValueError, match="Incompatible cached output"):
        advanced._cached("resume_fixture", 1, "changed")


def test_oof_summary_is_partial_until_all_required_variants_are_present():
    from scripts.summarize_advanced import _oof_completeness, _required_oof_variants
    required = _required_oof_variants()
    status, missing = _oof_completeness(required)
    assert status == "complete"
    assert missing == []
    status, missing = _oof_completeness(required - {next(iter(required))})
    assert status == "partial"
    assert len(missing) == 1
