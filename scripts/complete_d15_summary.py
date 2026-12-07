"""Add time/class/subject coverage aggregates to the isolated D15 extraction."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from fog_detection.advanced import _coverage_fraction, _raw_time_components, _window_support, extract_raw_events
from fog_detection.final_research import sensor_channel_configs
from fog_detection.preprocessing import CHANNELS, FS_HZ, MAX_INTERPOLATION_GAP, RECORD_KEYS, _fill_short_gaps, _split_at_time_gaps

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data/raw/sensor_data.csv"
BASELINE_META = ROOT / "data/processed/window_metadata.csv"
FINAL = ROOT / "artifacts/results/final_research"
D15 = FINAL / "D15_sensor_windows"


def _group_pattern(raw: pd.DataFrame) -> tuple[Counter[str], Counter[str], int]:
    """Return aggregate missing-device/channel patterns for low-coverage S1 events."""
    event_by_key: dict[tuple[int, int, int], list[dict[str, object]]] = {}
    events = extract_raw_events(raw, target=1, fs_hz=FS_HZ)
    for event in events:
        key = (event["subject_id"], event["session_id"], event["task_id"])
        event_by_key.setdefault(key, []).append(event)
    device_counts: Counter[str] = Counter()
    channel_counts: Counter[str] = Counter()
    zero_full_valid = 0
    cfg = json.loads((D15 / "S1_all_24" / "coverage_summary.json").read_text())
    if cfg["event_coverage"]["below_50_percent_events"] != 23:
        raise AssertionError("Expected 23 all-24 events below the D14 50% support threshold")
    meta = pd.read_csv(D15 / "S1_all_24" / "window_metadata.csv")
    support = _window_support(meta, _raw_time_components(raw, fs_hz=FS_HZ))
    low_events = {i for i, event in enumerate(events) if _coverage_fraction(event, support) < 0.5}
    event_to_index = {id(event): i for i, event in enumerate(events)}
    for key, frame in raw.groupby(RECORD_KEYS, sort=True, dropna=False, observed=True):
        int_key = tuple(int(v) for v in key)
        records = event_by_key.get(int_key, [])
        if not records:
            continue
        ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
        times = pd.to_numeric(ordered.timestamp, errors="coerce").to_numpy(float)
        values = ordered[CHANNELS].to_numpy(float, copy=True)
        for a, b in _split_at_time_gaps(times, 1.0 / FS_HZ):
            for j in range(len(CHANNELS)):
                values[a:b, j], _ = _fill_short_gaps(values[a:b, j], MAX_INTERPOLATION_GAP)
        for event in records:
            if event_to_index[id(event)] not in low_events:
                continue
            start = int(np.searchsorted(times, float(event["start"]), side="left"))
            end_time = float(event["end"])
            end = int(np.searchsorted(times, end_time - 1e-10, side="left"))
            if end <= start:
                end = start + int(event["sample_count"])
            chunk = values[start:end]
            channel_invalid = ~np.isfinite(chunk).all(axis=0)
            invalid_names = sorted(np.asarray(CHANNELS)[channel_invalid].tolist())
            if np.isfinite(chunk).all(axis=1).any():
                zero_full_valid += 0
            else:
                zero_full_valid += 1
            devices = sorted({name.split("_", 1)[0] for name in invalid_names})
            device_counts[" + ".join(devices) if devices else "no missing channels"] += 1
            channel_counts[";".join(invalid_names) if invalid_names else "no missing channels"] += 1
    if sum(device_counts.values()) != 23 or zero_full_valid != 23:
        raise AssertionError(f"Low event cause rows did not reconcile: patterns={sum(device_counts.values())}, zero_valid={zero_full_valid}")
    return device_counts, channel_counts, zero_full_valid


_RAW_CACHE: pd.DataFrame | None = None


def _load_raw_for_components() -> pd.DataFrame:
    global _RAW_CACHE
    if _RAW_CACHE is None:
        _RAW_CACHE = pd.read_csv(RAW_PATH, usecols=["timestamp", "fog", *RECORD_KEYS, *CHANNELS, "activity", "fog_severity"])
    return _RAW_CACHE


def build() -> None:
    raw = _load_raw_for_components()
    baseline = pd.read_csv(BASELINE_META)
    candidate_count = 10599
    components = _raw_time_components(raw, fs_hz=FS_HZ)
    raw_events = extract_raw_events(raw, target=1, fs_hz=FS_HZ)
    rows = []
    for name, channels in sensor_channel_configs().items():
        cfg_dir = D15 / name
        summary = json.loads((cfg_dir / "coverage_summary.json").read_text())
        metadata = pd.read_csv(cfg_dir / "window_metadata.csv")
        support = _window_support(metadata, components)
        total_nofog = covered_nofog = 0.0
        for key, frame in raw.groupby(RECORD_KEYS, sort=True, dropna=False, observed=True):
            ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
            times = pd.to_numeric(ordered.timestamp, errors="coerce").to_numpy(float)
            labels = pd.to_numeric(ordered.fog, errors="coerce").to_numpy(float)
            for comp_start, comp_end in _split_at_time_gaps(times, 1.0 / FS_HZ):
                comp_id = f"{int(key[0])}-{int(key[1])}-{int(key[2])}-{comp_start}"
                intervals = support.get((int(key[0]), int(key[1]), int(key[2]), comp_id), [])
                neg = np.isfinite(labels[comp_start:comp_end]) & (labels[comp_start:comp_end] == 0)
                starts = np.flatnonzero(neg & ~np.r_[False, neg[:-1]]) + comp_start
                ends = np.flatnonzero(neg & ~np.r_[neg[1:], False]) + comp_start + 1
                for start, end in zip(starts, ends):
                    interval = (float(times[start]), float(times[end - 1] + 1.0 / FS_HZ))
                    duration = interval[1] - interval[0]
                    total_nofog += duration
                    covered_nofog += sum(max(0.0, min(interval[1], b) - max(interval[0], a)) for a, b in intervals)
        count = int(summary["retained_window_count"])
        baseline_rows = metadata.loc[metadata.window_id < 8988]
        class_counts = summary["class_counts"]
        event_coverage = summary["event_coverage"]
        event_fractions = np.asarray([_coverage_fraction(event, support) for event in raw_events], dtype=float)
        low_mask = event_fractions < 0.5
        rows.append({
            "configuration": name,
            "channel_count": len(channels),
            "physical_imu_count": 1 if name in {"S3_left_ankle_6", "S4_right_ankle_6", "S5_left_ankle_gyro_3", "S6_right_ankle_gyro_3", "S7_back_imu_6", "S8_wrist_imu_6"} else 2 if name == "S2_both_ankles_12" else 4,
            "raw_grid_candidate_windows": candidate_count,
            "valid_window_count": count,
            "data_loss_windows_vs_raw_grid": candidate_count - count,
            "data_loss_fraction_vs_raw_grid": (candidate_count - count) / candidate_count,
            "no_fog_windows": int(class_counts.get("0", 0)),
            "fog_windows": int(class_counts.get("1", 0)),
            "no_fog_fraction": int(class_counts.get("0", 0)) / max(count, 1),
            "fog_fraction": int(class_counts.get("1", 0)) / max(count, 1),
            "patients_with_windows": int(summary["subjects_with_windows"]),
            "patients_with_positive_windows": int(summary["subjects_with_positive_windows"]),
            "common_8988_valid_windows": int(len(baseline_rows)),
            "common_8988_fog_windows": int((baseline_rows.label == 1).sum()),
            "raw_fog_events": int(event_coverage["raw_fog_events"]),
            "evaluable_events_at_50_percent": int(event_coverage["evaluable_events_at_50_percent"]),
            "events_below_50_percent": int(event_coverage["below_50_percent_events"]),
            "mean_event_coverage_fraction": float(event_fractions.mean()),
            "minimum_event_coverage_fraction": float(event_fractions.min()),
            "no_fog_recording_hours": total_nofog / 3600.0,
            "covered_no_fog_recording_hours": covered_nofog / 3600.0,
            "no_fog_recording_time_coverage_fraction": covered_nofog / total_nofog if total_nofog else 0.0,
            "low_coverage_event_missing_sensor_rows": int(summary["event_coverage"]["below_50_percent_reason_row_totals"]["missing_sensor_rows"]),
            "low_coverage_event_short_filter_rows": int(summary["event_coverage"]["below_50_percent_reason_row_totals"]["short_filter_segment_rows"]),
            "low_coverage_event_grid_edge_rows": int(summary["event_coverage"]["below_50_percent_reason_row_totals"]["grid_edge_rows"]),
        })
    final = pd.DataFrame(rows)
    final.to_csv(FINAL / "D15-sensor-coverage.csv", index=False)
    # Carry the aggregate-only event-cause table to the package root.
    pd.read_csv(D15 / "D15-low-coverage-event-causes.csv").to_csv(FINAL / "D15-low-coverage-event-causes.csv", index=False)
    device_counts, channel_counts, no_full_rows = _group_pattern(raw)
    reason = {
        "all24_below_threshold_events": 23,
        "events_with_zero_valid_all24_rows_after_permitted_interpolation": no_full_rows,
        "event_count_by_missing_sensor_position_pattern": dict(device_counts),
        "event_count_by_missing_channel_pattern": dict(channel_counts),
        "interpretation": "Observed signal coverage cause only; reduced sensor sets restore some temporal support, which does not establish clinical substitutability or model performance.",
    }
    (FINAL / "D15-low-coverage-channel-patterns.json").write_text(json.dumps(reason, indent=2) + "\n")
    print(final.to_string(index=False))


if __name__ == "__main__":
    build()
