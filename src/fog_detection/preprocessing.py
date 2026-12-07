"""Boundary-aware FoG-STAR signal processing and window generation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

RECORD_KEYS = ["subjectID", "sessionID", "taskID"]
CHANNELS = [f"{position}_{kind}_{axis}" for position in ("ankleL", "ankleR", "back", "wrist") for kind in ("acc", "gyro") for axis in "xyz"]
FS_HZ = 60.0
WINDOW_SIZE = 120
STRIDE = 30
MAX_INTERPOLATION_GAP = 12
FILTER_ORDER = 4
LOW_HZ, HIGH_HZ = 0.5, 20.0


@dataclass(frozen=True)
class ProcessingConfig:
    timestamp_unit: str = "seconds_inferred_from_observed_60_hz_interval"
    fs_hz: float = FS_HZ
    window_size: int = WINDOW_SIZE
    stride: int = STRIDE
    max_interpolation_gap: int = MAX_INTERPOLATION_GAP
    filter_order: int = FILTER_ORDER
    low_hz: float = LOW_HZ
    high_hz: float = HIGH_HZ
    fog_ratio_threshold: float = 0.5


def _split_at_time_gaps(times: np.ndarray, expected_dt: float) -> list[tuple[int, int]]:
    if not len(times):
        return []
    cuts = np.flatnonzero((np.diff(times) <= 0) | (np.diff(times) > 1.5 * expected_dt)) + 1
    bounds = [0, *cuts.tolist(), len(times)]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def _fill_short_gaps(values: np.ndarray, max_gap: int = MAX_INTERPOLATION_GAP) -> tuple[np.ndarray, int]:
    """Linearly fill only short, internally bracketed NaN/inf runs."""
    result = np.asarray(values, dtype=np.float64).copy()
    result[~np.isfinite(result)] = np.nan
    invalid = np.flatnonzero(np.isnan(result))
    if not len(invalid):
        return result, 0
    runs = np.split(invalid, np.flatnonzero(np.diff(invalid) > 1) + 1)
    filled = 0
    for run in runs:
        start, end = int(run[0]), int(run[-1]) + 1
        if len(run) <= max_gap and start > 0 and end < len(result):
            if np.isfinite(result[start - 1]) and np.isfinite(result[end]):
                result[start:end] = np.linspace(result[start - 1], result[end], len(run) + 2)[1:-1]
                filled += len(run)
    return result, filled


def _raw_candidates(labels: np.ndarray, times: np.ndarray, expected_dt: float, config: ProcessingConfig) -> list[tuple[int, int]]:
    candidates = []
    for start, end in _split_at_time_gaps(times, expected_dt):
        for offset in range(0, end - start - config.window_size + 1, config.stride):
            a, b = start + offset, start + offset + config.window_size
            if np.isfinite(labels[a:b]).all():
                candidates.append((a, b))
    return candidates


def _sensor_sets() -> list[tuple[str, list[str]]]:
    full = CHANNELS.copy()
    bilateral = [c for c in full if c.startswith(("ankleL_", "ankleR_"))]
    left = [c for c in full if c.startswith("ankleL_")]
    right = [c for c in full if c.startswith("ankleR_")]
    return [("all_24", full), ("bilateral_ankle_12", bilateral), ("left_ankle_6", left), ("right_ankle_6", right)]


def _config_fingerprint(input_hash: str, channels: list[str], config: ProcessingConfig) -> str:
    body = json.dumps({"input_hash": input_hash, "channels": channels, "config": asdict(config)}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def process_dataset(frame: pd.DataFrame, output_dir: Path, input_hash: str = "unknown", config: ProcessingConfig = ProcessingConfig()) -> dict[str, Any]:
    """Build fully valid filtered windows, selecting channels by coverage only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    needed = {"timestamp", "fog", *RECORD_KEYS, *CHANNELS}
    missing_columns = needed - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing preprocessing columns: {sorted(missing_columns)}")

    sos = butter(config.filter_order, [config.low_hz, config.high_hz], btype="bandpass", fs=config.fs_hz, output="sos")
    # scipy.signal.sosfiltfilt default pad length for this SOS filter.
    padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    expected_dt = 1.0 / config.fs_hz
    choices = _sensor_sets()
    attempted: list[dict[str, Any]] = []

    def build(channels: list[str]) -> tuple[list[np.ndarray], list[dict[str, Any]], dict[str, Any]]:
        windows: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        raw_candidate_count = 0
        filled_by_channel = {c: 0 for c in channels}
        sample_rows: dict[str, dict[str, int]] = {}
        window_id = 0
        for key, group in frame.groupby(RECORD_KEYS, sort=True, dropna=False, observed=True):
            group = group.sort_values("timestamp", kind="stable").reset_index(drop=True)
            times = group["timestamp"].to_numpy(dtype=np.float64)
            labels = group["fog"].to_numpy(dtype=np.float64)
            raw_candidates = _raw_candidates(labels, times, expected_dt, config)
            raw_candidate_count += len(raw_candidates)
            sid = str(int(key[0])) if pd.notna(key[0]) else "unknown"
            stats = sample_rows.setdefault(sid, {"rows": 0, "valid_after_fill": 0, "lost_rows": 0, "short_filter_segment_rows": 0, "fog_rows": 0, "fog_lost_rows": 0, "nofog_rows": 0, "nofog_lost_rows": 0, "short_filter_fog_rows": 0, "short_filter_nofog_rows": 0})
            stats["rows"] += len(group)
            values = group[channels].to_numpy(dtype=np.float64)
            time_segments = _split_at_time_gaps(times, expected_dt)
            # Interpolation is local to each continuous time segment, never across
            # a timestamp discontinuity even when the missing run is short.
            for time_start, time_end in time_segments:
                for j, channel in enumerate(channels):
                    values[time_start:time_end, j], filled = _fill_short_gaps(values[time_start:time_end, j], config.max_interpolation_gap)
                    filled_by_channel[channel] += filled
            valid = np.isfinite(values).all(axis=1) & np.isfinite(times) & np.isfinite(labels)
            stats["valid_after_fill"] += int(valid.sum())
            lost = ~valid
            stats["lost_rows"] += int(lost.sum())
            stats["fog_rows"] += int(np.count_nonzero(labels == 1))
            stats["nofog_rows"] += int(np.count_nonzero(labels == 0))
            stats["fog_lost_rows"] += int(np.count_nonzero(lost & (labels == 1)))
            stats["nofog_lost_rows"] += int(np.count_nonzero(lost & (labels == 0)))

            for time_start, time_end in time_segments:
                local_valid = valid[time_start:time_end]
                bad = np.flatnonzero(~local_valid)
                bounds = [0, *(bad + 1).tolist(), len(local_valid)]
                # Build contiguous valid signal segments. Invalid indices define segment boundaries.
                segments = []
                cursor = 0
                for idx in bad:
                    if idx > cursor:
                        segments.append((time_start + cursor, time_start + int(idx)))
                    cursor = int(idx) + 1
                if cursor < len(local_valid):
                    segments.append((time_start + cursor, time_end))
                for seg_start, seg_end in segments:
                    if seg_end - seg_start <= padlen:
                        stats["short_filter_segment_rows"] += seg_end - seg_start
                        stats["short_filter_fog_rows"] += int(np.count_nonzero(labels[seg_start:seg_end] == 1))
                        stats["short_filter_nofog_rows"] += int(np.count_nonzero(labels[seg_start:seg_end] == 0))
                        continue
                    filtered = sosfiltfilt(sos, values[seg_start:seg_end], axis=0)
                    segment_id = f"{int(key[0])}-{int(key[1])}-{int(key[2])}-{seg_start}"
                    for offset in range(0, len(filtered) - config.window_size + 1, config.stride):
                        a, b = seg_start + offset, seg_start + offset + config.window_size
                        local_labels = labels[a:b]
                        fog_ratio = float(np.mean(local_labels == 1))
                        label = int(fog_ratio >= config.fog_ratio_threshold)
                        windows.append(filtered[offset:offset + config.window_size].T.astype(np.float32, copy=False))
                        metadata.append({"window_id": window_id, "subject_id": int(key[0]), "session_id": int(key[1]), "task_id": int(key[2]), "segment_id": segment_id, "start_timestamp": float(times[a]), "end_timestamp": float(times[b - 1]), "fog_ratio": fog_ratio, "label": label})
                        window_id += 1
        candidate_labels = [m["label"] for m in metadata]
        counts = {str(k): int(v) for k, v in pd.Series(candidate_labels, dtype="int64").value_counts().sort_index().items()}
        return windows, metadata, {"raw_candidate_windows": raw_candidate_count, "retained_windows": len(windows), "retention": len(windows) / raw_candidate_count if raw_candidate_count else 0.0, "window_class_counts": counts, "filled_values_by_channel": filled_by_channel, "sample_loss_by_subject": sample_rows}

    chosen = None
    built = None
    best_six = None
    for name, channels in choices:
        windows, metadata, quality = build(channels)
        counts = quality["window_class_counts"]
        candidates = quality["raw_candidate_windows"]
        class_retention = {}
        if candidates:
            # Compare eligible windows by their actual binary label distribution.
            for label in (0, 1):
                raw_class_candidates = 0
                for _, group in frame.groupby(RECORD_KEYS, sort=True, dropna=False, observed=True):
                    g = group.sort_values("timestamp", kind="stable").reset_index(drop=True)
                    ls = g["fog"].to_numpy(dtype=np.float64)
                    ts = g["timestamp"].to_numpy(dtype=np.float64)
                    for a, b in _raw_candidates(ls, ts, expected_dt, config):
                        ratio = np.mean(ls[a:b] == 1)
                        raw_class_candidates += int((ratio >= config.fog_ratio_threshold) == bool(label))
                class_retention[str(label)] = counts.get(str(label), 0) / raw_class_candidates if raw_class_candidates else 0.0
        else:
            class_retention = {"0": 0.0, "1": 0.0}
        subjects_present = {m["subject_id"] for m in metadata}
        all_subjects = set(int(x) for x in frame["subjectID"].dropna().unique())
        quality["class_window_retention"] = class_retention
        quality["subjects_with_windows"] = len(subjects_present)
        quality["subjects_without_windows"] = sorted(all_subjects - subjects_present)
        quality["sensor_configuration"] = name
        attempted.append({k: v for k, v in quality.items() if k != "sample_loss_by_subject" and k != "filled_values_by_channel"})
        eligible = (quality["retention"] >= 0.80 and all(class_retention.get(str(label), 0.0) >= 0.70 for label in (0, 1)) and not quality["subjects_without_windows"])
        if len(channels) == 6:
            score = (quality["retention"], min(class_retention.values(), default=0.0), quality["subjects_with_windows"])
            if best_six is None or score > best_six[0]:
                best_six = (score, (name, channels), (windows, metadata, quality))
        if eligible:
            chosen, built = (name, channels), (windows, metadata, quality)
            break

    if chosen is None and best_six is not None:
        _, chosen, built = best_six

    assert chosen is not None and built is not None
    windows, metadata, quality = built
    cache_key = _config_fingerprint(input_hash, chosen[1], config)
    array_path, metadata_path = output_dir / "windows.npz", output_dir / "window_metadata.csv"
    np.savez_compressed(array_path, windows=np.stack(windows).astype(np.float32), channels=np.asarray(chosen[1]), cache_key=np.asarray(cache_key))
    pd.DataFrame(metadata).to_csv(metadata_path, index=False)
    for stats in quality["sample_loss_by_subject"].values():
        stats["total_lost_rows_including_short_filter_segments"] = stats["lost_rows"] + stats["short_filter_segment_rows"]
        stats["total_lost_fog_rows"] = stats["fog_lost_rows"] + stats["short_filter_fog_rows"]
        stats["total_lost_nofog_rows"] = stats["nofog_lost_rows"] + stats["short_filter_nofog_rows"]
    raw_fog_subjects = sorted(int(sid) for sid, rows in frame.groupby("subjectID", sort=True, observed=True) if rows["fog"].eq(1).any())
    window_fog_subjects = sorted({int(row["subject_id"]) for row in metadata if row["label"] == 1})
    report = {
        "config": asdict(config), "cache_key": cache_key, "input_hash": input_hash, "selected_sensor_configuration": chosen[0], "selected_channels": chosen[1],
        "channel_selection_rule": "first configuration meeting >=80% candidate-window retention, >=70% retention in each binary class, and no subject entirely lost; candidates and retention use sensor coverage only",
        "attempted_configurations": attempted, "filter": {"type": "Butterworth bandpass", "order": config.filter_order, "low_hz": config.low_hz, "high_hz": config.high_hz, "sampling_rate_hz": config.fs_hz, "method": "scipy.signal.sosfiltfilt", "sos_padlen": int(padlen), "short_segments_dropped": "segments of length <= sosfiltfilt padlen"},
        "windows": {k: v for k, v in quality.items() if k not in ("sample_loss_by_subject", "filled_values_by_channel")},
        "raw_sample_label_counts": {str(int(label)): int(count) for label, count in frame["fog"].value_counts().sort_index().items()},
        "raw_subjects_with_fog": raw_fog_subjects,
        "window_subjects_with_fog": window_fog_subjects,
        "subjects_with_raw_fog_but_no_positive_windows": sorted(set(raw_fog_subjects) - set(window_fog_subjects)),
        "filled_values_by_channel": quality["filled_values_by_channel"], "sample_loss_by_subject": quality["sample_loss_by_subject"],
        "outputs": {"windows": str(array_path), "metadata": str(metadata_path)},
    }
    (output_dir / "preprocessing_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def load_windows(processed_dir: Path) -> tuple[np.ndarray, pd.DataFrame, list[str], str]:
    data = np.load(processed_dir / "windows.npz", allow_pickle=False)
    metadata = pd.read_csv(processed_dir / "window_metadata.csv")
    return data["windows"], metadata, data["channels"].tolist(), str(data["cache_key"])
