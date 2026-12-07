"""D15 sensor-specific windows, isolated from the locked D1–D14 pipeline.

This module creates one common candidate-anchor set: baseline starts retain
their original IDs, while additional starts use a 60 Hz grid from each raw
continuous-time component. Sensor configurations are intentionally independent
of the D12 definitions in :mod:`fog_detection.advanced`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .preprocessing import (
    CHANNELS,
    FS_HZ,
    MAX_INTERPOLATION_GAP,
    RECORD_KEYS,
    STRIDE,
    WINDOW_SIZE,
    ProcessingConfig,
    _fill_short_gaps,
    _split_at_time_gaps,
)

ROOT = Path(__file__).resolve().parents[2]
FINAL_RESEARCH_ROOT = ROOT / "artifacts" / "results" / "final_research"
TIMESTAMP_TOLERANCE = 1e-8
RAW_EVENT_MIN_COVERAGE = 0.5


def sensor_channel_configs() -> dict[str, list[str]]:
    """Return the eight Task 10 configurations (separate from D12 S1–S8)."""
    return {
        "S1_all_24": CHANNELS.copy(),
        "S2_both_ankles_12": [c for c in CHANNELS if c.startswith(("ankleL_", "ankleR_"))],
        "S3_left_ankle_6": [c for c in CHANNELS if c.startswith("ankleL_")],
        "S4_right_ankle_6": [c for c in CHANNELS if c.startswith("ankleR_")],
        "S5_left_ankle_gyro_3": [c for c in CHANNELS if c.startswith("ankleL_gyro_")],
        "S6_right_ankle_gyro_3": [c for c in CHANNELS if c.startswith("ankleR_gyro_")],
        "S7_back_imu_6": [c for c in CHANNELS if c.startswith("back_")],
        "S8_wrist_imu_6": [c for c in CHANNELS if c.startswith("wrist_")],
    }


def _record_key(row: Any) -> tuple[int, int, int]:
    return (int(row.subject_id), int(row.session_id), int(row.task_id))


def _timestamp_equal(left: float, right: float) -> bool:
    return bool(np.isclose(float(left), float(right), rtol=0.0, atol=TIMESTAMP_TOLERANCE))


def _baseline_anchors(
    groups: dict[tuple[int, int, int], dict[str, Any]], baseline_metadata: pd.DataFrame
) -> dict[tuple[int, int, int, int], dict[str, Any]]:
    """Map existing baseline IDs to raw sorted row offsets via both timestamps."""
    required = {"window_id", "subject_id", "session_id", "task_id", "start_timestamp", "end_timestamp"}
    missing = required - set(baseline_metadata.columns)
    if missing:
        raise ValueError(f"Baseline metadata is missing columns: {sorted(missing)}")
    if baseline_metadata.window_id.duplicated().any():
        raise ValueError("Baseline window_id values must be unique")

    anchors: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    for row in baseline_metadata.sort_values("window_id", kind="stable").itertuples(index=False):
        key = _record_key(row)
        if key not in groups:
            raise ValueError(f"Baseline recording key is absent from raw data: {key}")
        times = groups[key]["times"]
        # The sorted raw recording allows a bounded lookup even for the full
        # multi-million-row source; avoid scanning every recording per window.
        timestamp = float(row.start_timestamp)
        left = int(np.searchsorted(times, timestamp - TIMESTAMP_TOLERANCE, side="left"))
        right = int(np.searchsorted(times, timestamp + TIMESTAMP_TOLERANCE, side="right"))
        start_candidates = range(left, right)
        starts = [int(start) for start in start_candidates if int(start) + WINDOW_SIZE <= len(times)
                  and _timestamp_equal(times[int(start) + WINDOW_SIZE - 1], float(row.end_timestamp))]
        if len(starts) != 1:
            raise ValueError(
                "Could not uniquely map baseline window to raw rows by recording key and start/end timestamps: "
                f"window_id={int(row.window_id)}, matches={len(starts)}"
            )
        start = starts[0]
        if np.any(np.diff(times[start : start + WINDOW_SIZE]) <= 0) or np.any(
            np.diff(times[start : start + WINDOW_SIZE]) > 1.5 / FS_HZ
        ):
            raise ValueError(f"Baseline window crosses a raw timestamp discontinuity: {int(row.window_id)}")
        anchor_key = (*key, start)
        if anchor_key in anchors:
            raise ValueError(f"Multiple baseline IDs map to one raw anchor: {anchor_key}")
        anchors[anchor_key] = {"window_id": int(row.window_id), "baseline": True, "raw_grid": False}
    if len(anchors) != len(baseline_metadata):
        raise AssertionError("Every baseline metadata row must map to exactly one raw anchor")
    return anchors


def _common_anchors(
    groups: dict[tuple[int, int, int], dict[str, Any]], baseline_metadata: pd.DataFrame, window_size: int, stride: int
) -> tuple[dict[tuple[int, int, int, int], dict[str, Any]], dict[int, tuple[int, int, int, int]]]:
    """Union baseline starts with component-origin grid starts and assign stable IDs."""
    anchors = _baseline_anchors(groups, baseline_metadata)
    for key, group in groups.items():
        labels = group["labels"]
        times = group["times"]
        for component_start, component_end in group["time_segments"]:
            for start in range(component_start, component_end - window_size + 1, stride):
                if not np.isfinite(labels[start : start + window_size]).all():
                    continue
                anchor_key = (*key, start)
                anchor = anchors.setdefault(anchor_key, {"baseline": False, "raw_grid": False})
                anchor["raw_grid"] = True

    baseline_ids = [int(value["window_id"]) for value in anchors.values() if value.get("baseline")]
    if sorted(baseline_ids) != list(range(len(baseline_metadata))):
        raise ValueError("Expected contiguous baseline window IDs beginning at zero")
    new_keys = sorted(
        (key for key, value in anchors.items() if not value.get("baseline")),
        key=lambda item: (
            item[0], item[1], item[2],
            groups[item[:3]]["component_start_by_row"][item[3]],
            item[3],
        ),
    )
    first_new_id = len(baseline_metadata)
    for offset, anchor_key in enumerate(new_keys):
        anchors[anchor_key]["window_id"] = first_new_id + offset
    id_to_anchor = {int(value["window_id"]): key for key, value in anchors.items()}
    if len(id_to_anchor) != len(anchors):
        raise AssertionError("Common anchors must have unique window IDs")
    return anchors, id_to_anchor


def _segments_from_valid(valid: np.ndarray, start: int, end: int) -> list[tuple[int, int]]:
    """Return half-open valid runs inside one already time-contiguous component."""
    bad = np.flatnonzero(~valid[start:end]) + start
    bounds: list[tuple[int, int]] = []
    cursor = start
    for index in bad:
        index = int(index)
        if index > cursor:
            bounds.append((cursor, index))
        cursor = index + 1
    if cursor < end:
        bounds.append((cursor, end))
    return bounds


def _event_coverage(
    raw: pd.DataFrame,
    metadata: pd.DataFrame,
    row_states: dict[tuple[int, int, int], dict[str, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use D14's support helpers and attribute low coverage to observed row states."""
    # Reuse the D14 implementation so D15 event coverage uses the same interval
    # semantics and raw-event extraction as the recorded event analysis.
    from .advanced import (
        RAW_EVENT_MIN_COVERAGE as D14_MIN_COVERAGE,
        _coverage_fraction,
        _raw_time_components,
        _window_support,
        extract_raw_events,
    )

    components = _raw_time_components(raw, fs_hz=FS_HZ)
    support = _window_support(metadata, components)
    events = extract_raw_events(raw, target=1, fs_hz=FS_HZ)
    detail: list[dict[str, Any]] = []
    category_sums = {"missing_sensor_rows": 0, "short_filter_segment_rows": 0, "grid_edge_rows": 0, "covered_rows": 0}
    low_category_sums = {key: 0 for key in category_sums}
    category_event_counts = {key: 0 for key in category_sums if key != "covered_rows"}
    below_count = 0

    for event_index, event in enumerate(events):
        key = (int(event["subject_id"]), int(event["session_id"]), int(event["task_id"]))
        fraction = float(_coverage_fraction(event, support))
        states = row_states[key]
        times = states["times"]
        component_start = int(str(event["segment_id"]).rsplit("-", 1)[-1])
        component_end = int(states["component_end_by_start"][component_start])
        event_mask = (np.arange(len(times)) >= component_start) & (np.arange(len(times)) < component_end)
        event_mask &= (times >= float(event["start"]) - TIMESTAMP_TOLERANCE) & (
            times < float(event["end"]) - TIMESTAMP_TOLERANCE
        )
        # Event intervals originate from raw label runs, so any selected-channel
        # loss is attributable to signal availability, not an unknown label.
        counts = {
            "missing_sensor_rows": int(np.count_nonzero(event_mask & ~states["sensor_valid"])),
            "short_filter_segment_rows": int(np.count_nonzero(event_mask & states["short_filter"])),
            "grid_edge_rows": int(np.count_nonzero(event_mask & states["filterable"] & ~states["window_covered"])),
            "covered_rows": int(np.count_nonzero(event_mask & states["window_covered"])),
        }
        is_low = fraction < float(D14_MIN_COVERAGE)
        below_count += int(is_low)
        for category, count in counts.items():
            category_sums[category] += count
            if is_low:
                low_category_sums[category] += count
            if category in category_event_counts and is_low and count:
                category_event_counts[category] += 1
        detail.append({
            "event_index": int(event_index),
            "subject_id": key[0],
            "session_id": key[1],
            "task_id": key[2],
            "segment_id": str(event["segment_id"]),
            "coverage_fraction": fraction,
            "evaluable_at_50_percent": bool(fraction >= float(D14_MIN_COVERAGE)),
            "event_raw_rows": int(event_mask.sum()),
            **counts,
        })
    summary = {
        "raw_fog_events": int(len(events)),
        "evaluable_events_at_50_percent": int(len(events) - below_count),
        "below_50_percent_events": int(below_count),
        "below_event_counts_with_reason_rows": category_event_counts,
        "below_50_percent_reason_row_totals": low_category_sums,
        "row_reason_totals_across_all_events": category_sums,
        "reason_policy": "Rows are classified after permitted short-gap interpolation; uncovered filterable rows are grid-edge/alignment loss.",
    }
    return detail, summary


def extract_d15_sensor_windows(
    raw: pd.DataFrame,
    baseline_metadata: pd.DataFrame,
    output_dir: Path | None = None,
    *,
    config: ProcessingConfig = ProcessingConfig(),
) -> dict[str, Any]:
    """Extract D15 sensor-specific windows without modifying D1–D14 artifacts.

    Existing baseline starts are mapped by recording key plus both endpoint
    timestamps and keep IDs 0–8,987. The shared anchor set also includes starts
    every ``stride`` raw rows from each continuous timestamp component. Extra
    IDs are assigned deterministically after the baseline ID range. Each sensor
    configuration independently interpolates short internal gaps, breaks at
    remaining invalid rows, drops valid runs no longer than ``sosfiltfilt``'s
    pad length, and filters with the baseline Butterworth settings.

    If ``output_dir`` is provided, per-configuration windows and metadata plus
    aggregate coverage summaries are written beneath ``artifacts/results/final_research``.
    Event-level patient identifiers are returned in memory for analysis but are
    never written by this function.
    """
    if config.fs_hz != FS_HZ or config.window_size != WINDOW_SIZE or config.stride != STRIDE:
        raise ValueError("D15 requires the frozen 60 Hz, 120-sample, stride-30 window geometry")
    required = {"timestamp", "fog", *RECORD_KEYS, *CHANNELS, "activity", "fog_severity"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Raw sensor frame is missing columns: {sorted(missing)}")
    if output_dir is not None:
        output_dir = Path(output_dir).resolve()
        if not output_dir.is_relative_to(FINAL_RESEARCH_ROOT.resolve()):
            raise ValueError(f"D15 outputs must remain under {FINAL_RESEARCH_ROOT}")

    expected_dt = 1.0 / config.fs_hz
    sos = butter(config.filter_order, [config.low_hz, config.high_hz], btype="bandpass", fs=config.fs_hz, output="sos")
    padlen = int(3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())))

    groups: dict[tuple[int, int, int], dict[str, Any]] = {}
    for group_key, frame in raw.groupby(RECORD_KEYS, sort=True, dropna=False, observed=True):
        key = tuple(int(value) for value in group_key)
        ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
        times = pd.to_numeric(ordered.timestamp, errors="coerce").to_numpy(dtype=np.float64)
        labels = pd.to_numeric(ordered.fog, errors="coerce").to_numpy(dtype=np.float64)
        time_segments = _split_at_time_gaps(times, expected_dt)
        component_start_by_row = np.full(len(ordered), -1, dtype=np.int64)
        component_end_by_start: dict[int, int] = {}
        for start, end in time_segments:
            component_start_by_row[start:end] = start
            component_end_by_start[start] = end
        groups[key] = {
            "frame": ordered,
            "times": times,
            "labels": labels,
            "time_segments": time_segments,
            "component_start_by_row": component_start_by_row,
            "component_end_by_start": component_end_by_start,
        }

    anchors, _ = _common_anchors(groups, baseline_metadata, config.window_size, config.stride)
    candidate_counts = {
        "common_anchor_count": int(len(anchors)),
        "baseline_anchor_count": int(len(baseline_metadata)),
        "expanded_anchor_count": int(len(anchors) - len(baseline_metadata)),
    }
    result: dict[str, Any] = {"configs": {}, "common_anchor_counts": candidate_counts, "filter_padlen": padlen}

    for config_name, channels in sensor_channel_configs().items():
        per_config_windows: list[np.ndarray] = []
        per_config_metadata: list[dict[str, Any]] = []
        row_states: dict[tuple[int, int, int], dict[str, np.ndarray]] = {}
        filled_by_channel = {channel: 0 for channel in channels}
        count_rows = {"raw_rows": 0, "sensor_valid_rows_after_fill": 0, "missing_sensor_rows_after_fill": 0,
                      "filterable_rows": 0, "short_filter_segment_rows": 0, "window_covered_rows": 0,
                      "filterable_rows_not_window_covered": 0}

        for key, group in groups.items():
            times, labels = group["times"], group["labels"]
            values = group["frame"][channels].to_numpy(dtype=np.float64, copy=True)
            for time_start, time_end in group["time_segments"]:
                for channel_index, channel in enumerate(channels):
                    values[time_start:time_end, channel_index], filled = _fill_short_gaps(
                        values[time_start:time_end, channel_index], config.max_interpolation_gap
                    )
                    filled_by_channel[channel] += int(filled)

            sensor_valid = np.isfinite(values).all(axis=1)
            valid = sensor_valid & np.isfinite(times) & np.isfinite(labels)
            short_filter = np.zeros(len(times), dtype=bool)
            filterable = np.zeros(len(times), dtype=bool)
            window_covered = np.zeros(len(times), dtype=bool)
            filtered_segment_by_row = np.full(len(times), -1, dtype=np.int64)
            config_anchors = sorted(
                ((anchor_key[3], anchor_key, anchor) for anchor_key, anchor in anchors.items() if anchor_key[:3] == key),
                key=lambda item: item[0],
            )
            anchors_by_start: dict[int, tuple[tuple[int, int, int, int], dict[str, Any]]] = {
                start: (anchor_key, anchor) for start, anchor_key, anchor in config_anchors
            }
            for time_start, time_end in group["time_segments"]:
                for segment_start, segment_end in _segments_from_valid(valid, time_start, time_end):
                    segment_length = segment_end - segment_start
                    if segment_length <= padlen:
                        short_filter[segment_start:segment_end] = True
                        continue
                    filterable[segment_start:segment_end] = True
                    filtered_segment_by_row[segment_start:segment_end] = segment_start
                    filtered = sosfiltfilt(sos, values[segment_start:segment_end], axis=0)
                    first_anchor = int(np.searchsorted([item[0] for item in config_anchors], segment_start, side="left"))
                    # Iterating the sorted anchors here avoids materializing a large
                    # per-record candidate tensor; only eligible windows are kept.
                    for start, anchor_key, anchor in config_anchors[first_anchor:]:
                        if start >= segment_end:
                            break
                        if start < segment_start or start + config.window_size > segment_end:
                            continue
                        offset = start - segment_start
                        labels_window = labels[start : start + config.window_size]
                        if not np.isfinite(labels_window).all():
                            continue
                        fog_ratio = float(np.mean(labels_window == 1))
                        metadata_row = {
                            "window_id": int(anchor["window_id"]),
                            "subject_id": key[0],
                            "session_id": key[1],
                            "task_id": key[2],
                            "segment_id": f"{key[0]}-{key[1]}-{key[2]}-{segment_start}",
                            "start_timestamp": float(times[start]),
                            "end_timestamp": float(times[start + config.window_size - 1]),
                            "fog_ratio": fog_ratio,
                            "label": int(fog_ratio >= config.fog_ratio_threshold),
                            "raw_row_start_offset": int(start),
                            "anchor_source": "baseline_and_raw_grid" if anchor.get("baseline") and anchor.get("raw_grid")
                                             else "baseline" if anchor.get("baseline") else "raw_component_grid",
                        }
                        per_config_metadata.append(metadata_row)
                        per_config_windows.append(filtered[offset : offset + config.window_size].T.astype(np.float32, copy=False))
                        window_covered[start : start + config.window_size] = True

            row_states[key] = {
                "times": times,
                "sensor_valid": sensor_valid,
                "short_filter": short_filter,
                "filterable": filterable,
                "window_covered": window_covered,
                "component_end_by_start": group["component_end_by_start"],
            }
            count_rows["raw_rows"] += len(times)
            count_rows["sensor_valid_rows_after_fill"] += int(sensor_valid.sum())
            count_rows["missing_sensor_rows_after_fill"] += int((~sensor_valid).sum())
            count_rows["filterable_rows"] += int(filterable.sum())
            count_rows["short_filter_segment_rows"] += int(short_filter.sum())
            count_rows["window_covered_rows"] += int(window_covered.sum())
            count_rows["filterable_rows_not_window_covered"] += int(np.count_nonzero(filterable & ~window_covered))

        metadata = pd.DataFrame(per_config_metadata).sort_values("window_id", kind="stable").reset_index(drop=True)
        if metadata.window_id.duplicated().any():
            raise AssertionError(f"{config_name}: duplicate common window IDs")
        window_array = np.stack(per_config_windows).astype(np.float32, copy=False) if per_config_windows else np.empty(
            (0, len(channels), config.window_size), dtype=np.float32
        )
        baseline_part = metadata.loc[metadata.window_id < len(baseline_metadata)]
        missing_baseline = sorted(set(range(len(baseline_metadata))) - set(baseline_part.window_id.astype(int)))
        if config_name == "S1_all_24":
            assert not missing_baseline, f"S1 must preserve every baseline window ID; missing={missing_baseline[:10]}"
            expected = baseline_metadata.sort_values("window_id", kind="stable").reset_index(drop=True)
            observed = baseline_part.sort_values("window_id", kind="stable").reset_index(drop=True)
            for column in ("subject_id", "session_id", "task_id", "start_timestamp", "end_timestamp", "label"):
                if column in expected and not np.allclose(
                    pd.to_numeric(expected[column], errors="coerce").to_numpy(dtype=np.float64),
                    pd.to_numeric(observed[column], errors="coerce").to_numpy(dtype=np.float64),
                    rtol=0.0,
                    atol=TIMESTAMP_TOLERANCE if "timestamp" in column else 0.0,
                ):
                    raise AssertionError(f"S1 baseline metadata mismatch for {column}")
            assert len(observed) == len(baseline_metadata)
        labels = metadata.label.to_numpy(dtype=np.int64) if len(metadata) else np.empty(0, dtype=np.int64)
        event_detail, event_summary = _event_coverage(raw, metadata, row_states)
        coverage_summary = {
            **candidate_counts,
            **count_rows,
            "channel_count": int(len(channels)),
            "retained_window_count": int(len(metadata)),
            "baseline_window_count": int(len(baseline_part)),
            "expanded_window_count": int(len(metadata) - len(baseline_part)),
            "missing_baseline_window_ids": missing_baseline,
            "class_counts": {str(label): int(np.count_nonzero(labels == label)) for label in (0, 1)},
            "subjects_with_windows": int(metadata.subject_id.nunique()) if len(metadata) else 0,
            "subjects_with_positive_windows": int(metadata.loc[metadata.label == 1, "subject_id"].nunique()) if len(metadata) else 0,
            "filled_values_by_channel": filled_by_channel,
            "event_coverage": event_summary,
        }
        result["configs"][config_name] = {
            "channels": channels,
            "windows": window_array,
            "metadata": metadata,
            "coverage": coverage_summary,
            "event_coverage_detail": event_detail,
        }

        if output_dir is not None:
            config_dir = output_dir / config_name
            config_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(config_dir / "windows.npz", windows=window_array, channels=np.asarray(channels))
            metadata.to_csv(config_dir / "window_metadata.csv", index=False)
            (config_dir / "coverage_summary.json").write_text(
                json.dumps(coverage_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

    if output_dir is not None:
        top_summary = {
            "protocol": {
                "sampling_rate_hz": config.fs_hz,
                "window_size_samples": config.window_size,
                "stride_samples": config.stride,
                "max_internal_interpolation_gap_samples": config.max_interpolation_gap,
                "filter": "Butterworth bandpass, order 4, 0.5–20 Hz, scipy.signal.sosfiltfilt",
                "filter_padlen": padlen,
                "baseline_id_policy": "IDs 0–8,987 mapped by subject/session/task and start/end timestamps",
                "expanded_id_policy": "IDs >=8,988 sorted by subject/session/task/component start/raw row offset",
                "D12_sensor_configs_reused": False,
                "raw_window_candidate_policy": "Every 30 rows from the start of each raw timestamp-contiguous component; unioned with baseline starts.",
            },
            "common_anchor_counts": candidate_counts,
            "configurations": {name: values["coverage"] for name, values in result["configs"].items()},
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "D15_coverage_summary.json").write_text(
            json.dumps(top_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        sensor_rows = []
        cause_rows = []
        for name, values in result["configs"].items():
            coverage = values["coverage"]
            event_fractions = [float(row["coverage_fraction"]) for row in values["event_coverage_detail"]]
            sensor_rows.append({
                "configuration": name,
                "channel_count": int(coverage["channel_count"]),
                "valid_window_count": int(coverage["retained_window_count"]),
                "event_coverage_fraction_mean": float(np.mean(event_fractions)) if event_fractions else 0.0,
            })
            cause = coverage["event_coverage"]
            cause_rows.append({
                "configuration": name,
                "raw_fog_events": int(cause["raw_fog_events"]),
                "evaluable_events_at_50_percent": int(cause["evaluable_events_at_50_percent"]),
                "below_50_percent_events": int(cause["below_50_percent_events"]),
                **{f"low_{key}": int(value) for key, value in cause["below_50_percent_reason_row_totals"].items()},
                **{f"low_events_with_{key}": int(value) for key, value in cause["below_event_counts_with_reason_rows"].items()},
            })
        pd.DataFrame(sensor_rows, columns=[
            "configuration", "channel_count", "valid_window_count", "event_coverage_fraction_mean"
        ]).to_csv(output_dir / "D15-sensor-coverage.csv", index=False)
        pd.DataFrame(cause_rows).to_csv(output_dir / "D15-low-coverage-event-causes.csv", index=False)
    return result
