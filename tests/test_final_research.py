"""Regression tests for isolated D15 sensor-coverage research helpers."""

import numpy as np
import pandas as pd
import pytest

from fog_detection.final_research import (
    _baseline_anchors,
    _common_anchors,
    _segments_from_valid,
    extract_d15_sensor_windows,
    sensor_channel_configs,
)
from fog_detection.preprocessing import CHANNELS, RECORD_KEYS


def _raw_group(length: int = 180) -> dict:
    times = np.arange(length, dtype=np.float64) / 60.0
    return {
        "times": times,
        "labels": np.zeros(length, dtype=np.float64),
        "time_segments": [(0, length)],
        "component_start_by_row": np.zeros(length, dtype=np.int64),
        "component_end_by_start": {0: length},
    }


def _baseline_metadata(times: np.ndarray, start: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        [{
            "window_id": 0,
            "subject_id": 1,
            "session_id": 1,
            "task_id": 1,
            "start_timestamp": times[start],
            "end_timestamp": times[start + 119],
        }]
    )


def test_sensor_configurations_match_task10_devices_and_channels():
    configs = sensor_channel_configs()
    assert list(configs) == [
        "S1_all_24", "S2_both_ankles_12", "S3_left_ankle_6", "S4_right_ankle_6",
        "S5_left_ankle_gyro_3", "S6_right_ankle_gyro_3", "S7_back_imu_6", "S8_wrist_imu_6",
    ]
    assert [len(channels) for channels in configs.values()] == [24, 12, 6, 6, 3, 3, 6, 6]
    assert configs["S1_all_24"] == CHANNELS


def test_baseline_anchor_mapping_uses_record_key_and_both_timestamps():
    group = _raw_group()
    anchors = _baseline_anchors({(1, 1, 1): group}, _baseline_metadata(group["times"]))
    assert anchors[(1, 1, 1, 30)] == {"window_id": 0, "baseline": True, "raw_grid": False}


def test_baseline_anchor_mapping_rejects_duplicate_window_ids():
    group = _raw_group()
    metadata = pd.concat([_baseline_metadata(group["times"])] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        _baseline_anchors({(1, 1, 1): group}, metadata)


@pytest.mark.parametrize(
    "updates",
    [
        {"end_timestamp": 2.5},
        {"subject_id": 2},
    ],
    ids=["wrong-end-timestamp", "wrong-recording-key"],
)
def test_baseline_anchor_mapping_rejects_endpoint_or_record_mismatch(updates):
    group = _raw_group()
    metadata = _baseline_metadata(group["times"]).assign(**updates)
    with pytest.raises(ValueError, match="recording key is absent|Could not uniquely map"):
        _baseline_anchors({(1, 1, 1): group}, metadata)


def test_common_anchor_union_preserves_baseline_id_and_assigns_stable_extras():
    group = _raw_group()
    anchors, id_to_anchor = _common_anchors({(1, 1, 1): group}, _baseline_metadata(group["times"]), 120, 30)
    assert anchors[(1, 1, 1, 30)]["window_id"] == 0
    assert id_to_anchor == {0: (1, 1, 1, 30), 1: (1, 1, 1, 0), 2: (1, 1, 1, 60)}


def test_valid_segments_break_at_missing_rows_without_bridging():
    valid = np.array([True, True, False, True, True, False, True])
    assert _segments_from_valid(valid, 0, len(valid)) == [(0, 2), (3, 5), (6, 7)]


def test_d15_refuses_output_outside_final_research(tmp_path):
    columns = ["timestamp", "fog", *RECORD_KEYS, *CHANNELS, "activity", "fog_severity"]
    raw = pd.DataFrame(columns=columns)
    with pytest.raises(ValueError, match="outputs must remain under"):
        extract_d15_sensor_windows(raw, pd.DataFrame(), tmp_path / "outside")


def test_d15_extraction_preserves_anchors_and_attributes_event_sensor_loss():
    length = 360
    times = np.arange(length, dtype=np.float64) / 60.0
    raw = pd.DataFrame({
        "timestamp": times,
        "fog": np.r_[np.ones(120, dtype=np.int64), np.zeros(length - 120, dtype=np.int64)],
        "subjectID": np.ones(length, dtype=np.int64),
        "sessionID": np.ones(length, dtype=np.int64),
        "taskID": np.ones(length, dtype=np.int64),
        **{channel: np.sin(times * (index + 1)) for index, channel in enumerate(CHANNELS)},
        "activity": np.ones(length, dtype=np.int64),
        "fog_severity": np.r_[np.ones(120, dtype=np.int64), np.zeros(length - 120, dtype=np.int64)],
    })
    raw.loc[:119, "ankleL_acc_x"] = np.nan
    baseline = _baseline_metadata(times, start=180).assign(label=0)

    result = extract_d15_sensor_windows(raw, baseline)
    shuffled_result = extract_d15_sensor_windows(raw.sample(frac=1, random_state=7), baseline)

    assert result["common_anchor_counts"]["baseline_anchor_count"] == 1
    for name in sensor_channel_configs():
        metadata = result["configs"][name]["metadata"]
        shuffled = shuffled_result["configs"][name]["metadata"]
        assert metadata.window_id.is_unique
        assert metadata.loc[metadata.window_id == 0, "start_timestamp"].item() == times[180]
        pd.testing.assert_frame_equal(metadata, shuffled)

    all_channels = result["configs"]["S1_all_24"]
    right_ankle = result["configs"]["S4_right_ankle_6"]
    assert all_channels["coverage"]["event_coverage"]["raw_fog_events"] == 1
    assert all_channels["coverage"]["event_coverage"]["evaluable_events_at_50_percent"] == 0
    assert all_channels["event_coverage_detail"][0]["missing_sensor_rows"] == 120
    assert all_channels["event_coverage_detail"][0]["short_filter_segment_rows"] == 0
    assert all_channels["event_coverage_detail"][0]["grid_edge_rows"] == 0
    assert right_ankle["coverage"]["event_coverage"]["evaluable_events_at_50_percent"] == 1
    assert right_ankle["event_coverage_detail"][0]["coverage_fraction"] == pytest.approx(1.0)
