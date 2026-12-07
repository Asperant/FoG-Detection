import numpy as np
import pandas as pd
import pytest
import torch

from fog_detection.evaluation import binary_metrics, make_splits, validate_oof
from fog_detection.features import extract_features
from fog_detection.models import FoGCNN, fit_channel_scaler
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
