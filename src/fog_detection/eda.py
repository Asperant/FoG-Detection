"""Memory-conscious descriptive analysis for the FoG-STAR CSV files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "legend.fontsize": 7,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
})

RECORD_KEYS = ["subjectID", "sessionID", "taskID"]
ID_COLUMNS = [*RECORD_KEYS, "activity", "fog", "fog_severity"]
NOMINAL_FS_HZ = 60.0
EXPECTED_ACTIVITY = {
    1: "Walking",
    2: "Sit",
    3: "Stand",
    4: "Sit-to-Stand",
    5: "Stand-to-Sit",
    6: "Turn Right",
    7: "Turn Left",
}
EXPECTED_SEVERITY = {1: "Shuffling", 2: "Trembling", 3: "Akinesia"}
EXPECTED_TASK = {
    1: "Timed Up-and-Go",
    2: "Stand 1 minute",
    3: "Walk back and forth",
    4: "Walk through doorway",
    5: "Walk while carrying water",
    6: "Walk while counting backward",
    7: "360-degree turn",
}
SENSOR_PATTERN = re.compile(r"^(ankleL|ankleR|back|wrist)_(acc|gyro)_([xyz])$")


def load_sensor_data(path: Path) -> pd.DataFrame:
    """Load CSV with compact signal dtypes while keeping timestamps precise."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    dtypes: dict[str, str] = {}
    for column in header:
        if column == "timestamp":
            dtypes[column] = "float64"
        elif SENSOR_PATTERN.match(column):
            dtypes[column] = "float32"
        elif column in ID_COLUMNS:
            dtypes[column] = "Int64"
    return pd.read_csv(path, dtype=dtypes, low_memory=False)


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def _sensor_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if SENSOR_PATTERN.match(column)]


def _valid_groups(frame: pd.DataFrame):
    required = ["timestamp", *RECORD_KEYS]
    valid = frame.dropna(subset=required)
    return valid.groupby(RECORD_KEYS, sort=True, observed=True)


def _group_deltas(group: pd.DataFrame) -> np.ndarray:
    times = group["timestamp"].to_numpy(dtype=np.float64)
    return np.diff(times)


def _timestamp_timebase(median_delta: float) -> tuple[str, float, float]:
    """Infer timestamp scale only when a 60 Hz interval makes it unambiguous."""
    expected_seconds = 1.0 / NOMINAL_FS_HZ
    expected_milliseconds = 1000.0 / NOMINAL_FS_HZ
    if np.isfinite(median_delta) and abs(median_delta - expected_seconds) / expected_seconds <= 0.05:
        return "seconds_inferred_from_observed_60_hz_interval", expected_seconds, 1.0
    if np.isfinite(median_delta) and abs(median_delta - expected_milliseconds) / expected_milliseconds <= 0.05:
        return "milliseconds_consistent_with_record", expected_milliseconds, 1 / 1000
    return "unresolved_from_observed_interval", expected_seconds, 1.0


def _segments(group: pd.DataFrame, expected_dt: float) -> list[pd.DataFrame]:
    """Split one subject/session/task record at backward time or long gaps."""
    ordered = group
    times = ordered["timestamp"].to_numpy(dtype=np.float64)
    if len(ordered) == 0:
        return []
    cuts = np.flatnonzero((np.diff(times) <= 0) | (np.diff(times) > 1.5 * expected_dt)) + 1
    boundaries = [0, *cuts.tolist(), len(ordered)]
    return [ordered.iloc[start:end] for start, end in zip(boundaries[:-1], boundaries[1:]) if end > start]


def _events(frame: pd.DataFrame, expected_dt: float, time_scale_to_seconds: float = 1 / 1000) -> list[dict[str, Any]]:
    events = []
    for key, group in _valid_groups(frame):
        for segment in _segments(group, expected_dt):
            labels = segment["fog"].fillna(-1).to_numpy(dtype=np.int64)
            indexes = np.flatnonzero(labels == 1)
            if not len(indexes):
                continue
            runs = np.split(indexes, np.flatnonzero(np.diff(indexes) != 1) + 1)
            times = segment["timestamp"].to_numpy(dtype=np.float64)
            for run in runs:
                if not len(run):
                    continue
                first, last = int(run[0]), int(run[-1])
                events.append({
                    "subjectID": int(key[0]),
                    "sessionID": int(key[1]),
                    "taskID": int(key[2]),
                    "start_timestamp_ms": float(times[first]),
                    "end_timestamp_ms": float(times[last]),
                    "samples": int(len(run)),
                    "duration_seconds": float((times[last] - times[first] + expected_dt) * time_scale_to_seconds),
                    "severity_values": sorted(int(v) for v in segment.iloc[run]["fog_severity"].dropna().unique()),
                })
    return events


def analyze_dataset(raw_dir: Path, result_dir: Path, figure_dir: Path) -> dict[str, Any]:
    sensor_path = raw_dir / "sensor_data.csv"
    clinical_path = raw_dir / "clinical_data.csv"
    if not sensor_path.is_file() or not clinical_path.is_file():
        raise FileNotFoundError("Expected sensor_data.csv and clinical_data.csv in data/raw; run scripts/download_dataset.py first.")

    frame = load_sensor_data(sensor_path)
    clinical = pd.read_csv(clinical_path)
    sensor_columns = _sensor_columns(frame)
    if not {"timestamp", *RECORD_KEYS, "activity", "fog", "fog_severity"}.issubset(frame.columns):
        raise ValueError("Sensor CSV is missing required timestamp, ID, or annotation columns")

    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = raw_dir / "download_manifest.json"
    manifest = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    readme_path = raw_dir / "README.txt"
    readme_text = readme_path.read_text(encoding="utf-8", errors="replace") if readme_path.exists() else ""
    readme_version_match = re.search(r"^Version:\s*(.+)$", readme_text, flags=re.MULTILINE)
    readme_version = readme_version_match.group(1).strip() if readme_version_match else None
    missing = frame.isna().sum()
    numeric = frame.select_dtypes(include=["number"])
    infinite = pd.Series(np.isinf(numeric.to_numpy(dtype=np.float64)).sum(axis=0), index=numeric.columns)
    exact_duplicates = int(frame.duplicated().sum())
    valid_groups = list(_valid_groups(frame))
    diffs = np.concatenate([_group_deltas(group) for _, group in valid_groups if len(group) > 1])
    positive_diffs = diffs[diffs > 0]
    median_dt = float(np.median(positive_diffs)) if len(positive_diffs) else float("nan")
    observed_fs = 1000.0 / median_dt if 0 < median_dt < 1000 else float("nan")
    timestamp_unit, expected_dt, time_scale_to_seconds = _timestamp_timebase(median_dt)
    observed_fs = 1.0 / (median_dt * time_scale_to_seconds) if median_dt > 0 else float("nan")
    nonpositive_diffs = int(np.count_nonzero(diffs <= 0))
    long_gap_diffs = int(np.count_nonzero(diffs > 1.5 * expected_dt))
    irregular_diffs = nonpositive_diffs + long_gap_diffs

    fog_counts = frame["fog"].value_counts(dropna=False).sort_index()
    class_counts = {str(label): int(count) for label, count in fog_counts.items()}
    subject_ids = sorted(int(x) for x in frame["subjectID"].dropna().unique())
    clinical_subject_ids = sorted(int(x) for x in clinical["subjectID"].dropna().unique()) if "subjectID" in clinical else []
    per_subject = {}
    for subject_id, subject in frame.groupby("subjectID", dropna=True, sort=True):
        labels = subject["fog"].value_counts(dropna=False)
        per_subject[str(int(subject_id))] = {
            "samples": int(len(subject)),
            "fog_0": int(labels.get(0, 0)),
            "fog_1": int(labels.get(1, 0)),
            "fog_missing": int(subject["fog"].isna().sum()),
            "recordings_subject_session_task": int(subject[RECORD_KEYS[1:]].drop_duplicates().shape[0]),
        }

    # Duration sums use one independently timed subject/session/task record at a time.
    subject_durations = {str(subject_id): 0.0 for subject_id in subject_ids}
    record_durations = []
    gap_count = 0
    for key, group in valid_groups:
        times = group["timestamp"].to_numpy(dtype=np.float64)
        delta = np.diff(times)
        local = delta[delta > 0]
        local_dt = float(np.median(local)) if len(local) else expected_dt
        chunks = _segments(group, local_dt)
        gap_count += max(0, len(chunks) - 1)
        duration = 0.0
        for chunk in chunks:
            t = chunk["timestamp"].to_numpy(dtype=np.float64)
            if len(t):
                duration += max(0.0, float(t[-1] - t[0] + local_dt)) * time_scale_to_seconds
        sid = str(int(key[0]))
        subject_durations[sid] = subject_durations.get(sid, 0.0) + duration
        record_durations.append({"subjectID": int(key[0]), "sessionID": int(key[1]), "taskID": int(key[2]), "duration_seconds": duration})

    events = _events(frame, expected_dt, time_scale_to_seconds)
    activities = frame["activity"].value_counts(dropna=False).sort_index()
    tasks = frame["taskID"].value_counts(dropna=False).sort_index()
    fog_rows = frame.loc[frame["fog"].eq(1)]
    severities = fog_rows["fog_severity"].value_counts(dropna=False).sort_index()
    channel_missing = {column: int(missing.get(column, 0)) for column in sensor_columns}
    invalid_required = int(frame[["timestamp", *RECORD_KEYS]].isna().any(axis=1).sum())
    duplicate_keys = int(frame.duplicated(subset=[*RECORD_KEYS, "timestamp"]).sum())

    summary: dict[str, Any] = {
        "source": {
            "doi": manifest.get("doi", "10.5281/zenodo.17838806"),
            "record_url": manifest.get("record_url", "https://zenodo.org/records/17838806"),
            "version": manifest.get("version"),
            "license": manifest.get("license", "cc-by-4.0"),
            "files": manifest.get("files", []),
            "listed_files_total_bytes": int(sum(item["size_bytes"] for item in manifest.get("files", []))),
            "listed_file_count": len(manifest.get("files", [])),
            "sensor_file_bytes": sensor_path.stat().st_size,
            "clinical_file_bytes": clinical_path.stat().st_size,
            "sensor_format": sensor_path.suffix.lstrip("."),
            "clinical_format": clinical_path.suffix.lstrip("."),
        },
        "schema": {
            "sensor_rows": int(len(frame)),
            "sensor_columns": int(len(frame.columns)),
            "sensor_column_names": frame.columns.tolist(),
            "clinical_rows": int(len(clinical)),
            "clinical_columns": int(len(clinical.columns)),
            "clinical_column_names": clinical.columns.tolist(),
            "sensor_channel_count": int(len(sensor_columns)),
            "sensor_channels": sensor_columns,
            "sensor_positions": sorted({SENSOR_PATTERN.match(c).group(1) for c in sensor_columns}),
            "accelerometer_channels": [c for c in sensor_columns if "_acc_" in c],
            "gyroscope_channels": [c for c in sensor_columns if "_gyro_" in c],
            "sensor_units_from_record": {"acc": "g", "gyro": "degree/second"},
        },
        "participants": {
            "sensor_subject_count": len(subject_ids),
            "sensor_subject_ids": subject_ids,
            "clinical_subject_count": len(clinical_subject_ids),
            "clinical_subject_ids": clinical_subject_ids,
            "subjects_without_fog_samples": sorted(int(sid) for sid, values in per_subject.items() if values["fog_1"] == 0),
            "subjects_without_valid_fog_labels": sorted(int(sid) for sid, values in per_subject.items() if values["fog_0"] + values["fog_1"] == 0),
            "per_subject": per_subject,
            "duration_seconds_by_subject": subject_durations,
        },
        "recordings": {
            "subject_session_task_group_count": len(valid_groups),
            "unique_session_ids": sorted(int(v) for v in frame["sessionID"].dropna().unique()),
            "unique_task_ids": sorted(int(v) for v in frame["taskID"].dropna().unique()),
            "task_sample_counts": {str(_json_value(k)): int(v) for k, v in tasks.items()},
            "task_meanings_from_record": {str(k): v for k, v in EXPECTED_TASK.items()},
            "unlisted_task_codes": sorted(int(v) for v in frame["taskID"].dropna().unique() if int(v) not in EXPECTED_TASK),
            "subject_session_task_duration_seconds": record_durations,
            "timestamp_gap_or_nonincreasing_split_count": int(gap_count),
            "rows_missing_timestamp_or_record_ids": invalid_required,
        },
        "sampling": {
            "nominal_hz_from_record": NOMINAL_FS_HZ,
            "timestamp_unit_from_record": "milliseconds",
            "timestamp_unit_interpreted_for_analysis": timestamp_unit,
            "observed_median_delta_timestamp_units_within_subject_session_task": median_dt,
            "observed_sampling_hz_from_median_delta": observed_fs,
            "positive_delta_p01_timestamp_units": float(np.percentile(positive_diffs, 1)) if len(positive_diffs) else None,
            "positive_delta_p99_timestamp_units": float(np.percentile(positive_diffs, 99)) if len(positive_diffs) else None,
            "nonpositive_timestamp_deltas_within_record": nonpositive_diffs,
            "gaps_over_1_5_nominal_interval_within_record": long_gap_diffs,
            "timestamp_ordered_within_record": nonpositive_diffs == 0,
            "timestamp_intervals_regular_at_nominal_sampling_rate": irregular_diffs == 0,
        },
        "labels": {
            "fog_counts_including_missing": class_counts,
            "fog_class_meanings_from_record": {"0": "No FoG", "1": "FoG"},
            "fog_severity_counts_where_fog": {str(_json_value(k)): int(v) for k, v in severities.items()},
            "severity_meanings_from_record": {str(k): v for k, v in EXPECTED_SEVERITY.items()},
            "activity_counts": {str(_json_value(k)): int(v) for k, v in activities.items()},
            "activity_meanings_from_record": {str(k): v for k, v in EXPECTED_ACTIVITY.items()},
            "unlisted_activity_codes": sorted(int(v) for v in frame["activity"].dropna().unique() if int(v) not in EXPECTED_ACTIVITY),
            "unlisted_fog_values": sorted(_json_value(v) for v in frame["fog"].dropna().unique() if v not in [0, 1]),
            "unlisted_severity_values_during_fog": sorted(_json_value(v) for v in fog_rows["fog_severity"].dropna().unique() if int(v) not in EXPECTED_SEVERITY),
            "events": events,
            "event_count": len(events),
            "event_duration_seconds": [event["duration_seconds"] for event in events],
            "event_duration_summary_seconds": {
                "min": min((e["duration_seconds"] for e in events), default=None),
                "median": float(np.median([e["duration_seconds"] for e in events])) if events else None,
                "max": max((e["duration_seconds"] for e in events), default=None),
            },
        },
        "quality": {
            "missing_values_by_column": {str(k): int(v) for k, v in missing.items()},
            "missing_values_by_sensor_channel": channel_missing,
            "infinite_values_by_numeric_column": {str(k): int(v) for k, v in infinite.items()},
            "exact_duplicate_rows": exact_duplicates,
            "duplicate_subject_session_task_timestamp_keys": duplicate_keys,
            "invalid_required_key_or_timestamp_rows": invalid_required,
            "fog_labels_missing": int(frame["fog"].isna().sum()),
            "rows_without_valid_binary_fog_label": int((~frame["fog"].isin([0, 1])).sum()),
            "clinical_missing_values_by_column": {str(k): int(v) for k, v in clinical.isna().sum().items()},
            "clinical_sensor_subject_id_mismatch_sensor_only": sorted(set(subject_ids) - set(clinical_subject_ids)),
            "clinical_sensor_subject_id_mismatch_clinical_only": sorted(set(clinical_subject_ids) - set(subject_ids)),
        },
        "documentation_consistency": {
            "zenodo_record_version": manifest.get("version"),
            "readme_txt_version_claim": readme_version,
            "zenodo_and_readme_version_claims_match": str(manifest.get("version")) == str(readme_version) if readme_version is not None else None,
            "record_claims_22_participants_matches_sensor_data": len(subject_ids) == 22,
            "record_claims_31_sensor_columns_matches": len(frame.columns) == 31,
            "record_claims_24_channels_matches": len(sensor_columns) == 24,
            "record_claims_60_hz_matches_median_within_5_percent": bool(np.isfinite(observed_fs) and abs(observed_fs - NOMINAL_FS_HZ) / NOMINAL_FS_HZ <= 0.05),
            "record_claims_timestamp_milliseconds_match_observed_60_hz_step": timestamp_unit == "milliseconds_consistent_with_record",
            "record_claims_7_activity_codes_all_present": set(frame["activity"].dropna().unique()) == set(EXPECTED_ACTIVITY),
            "record_claims_binary_fog_labels_only": set(frame["fog"].dropna().unique()).issubset({0, 1}),
            "record_claims_severity_values_during_fog_match_1_to_3": set(fog_rows["fog_severity"].dropna().unique()).issubset(set(EXPECTED_SEVERITY)),
            "physical_sensor_units_can_be_confirmed_from_csv_alone": False,
            "note": "The record claims milliseconds, but the observed 0.01667 timestamp step matches 60 Hz only when interpreted as seconds. Durations use that data-derived interpretation; confirm timestamp semantics with the dataset authors. Sensor physical calibration units cannot be independently verified from the CSV alone.",
        },
        "analysis_notes": {
            "timestamp_unit_conflict": "Zenodo README documents milliseconds, but the observed median step of about 0.01667 matches a 60 Hz interval in seconds. Durations and plots use seconds inferred from the data; confirm with dataset authors before downstream use.",
            "boundary_rule_for_future_processing": "subjectID + sessionID + taskID, split further at non-increasing timestamps or gaps > 1.5 nominal intervals; validate threshold from observed data before preprocessing.",
            "exclusion_policy": "No rows are removed by this EDA. Rows lacking timestamp/subject/session/task, invalid or missing FoG labels, and discontinuous intervals must be reviewed and handled explicitly before modeling.",
            "label_window_policy": "Not implemented in Task 01. Decide later whether a window requires any FoG samples or a minimum FoG proportion; keep unknown labels separate.",
            "class_imbalance_policy": "Report per-subject sample and event distributions; choose any weighting/resampling using training data only after patient split.",
            "filter_window_feature_extraction": "Not implemented in Task 01.",
        },
    }
    summary = _json_value(summary)

    _plot_class_distribution(frame, figure_dir)
    _plot_subject_classes(frame, figure_dir)
    _plot_subject_duration(subject_durations, figure_dir)
    _plot_event_durations(events, figure_dir)
    _plot_missing_channels(channel_missing, len(frame), figure_dir)
    _plot_sample_signals(frame, sensor_columns, figure_dir, expected_dt, time_scale_to_seconds)
    _plot_fog_boundaries(frame, figure_dir, expected_dt, time_scale_to_seconds)

    (result_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_class_distribution(frame: pd.DataFrame, figure_dir: Path) -> None:
    counts = frame["fog"].map({0: "No FoG", 1: "FoG"}).fillna("Missing/other").value_counts()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    counts.reindex(["No FoG", "FoG", "Missing/other"], fill_value=0).plot.bar(ax=ax, color=["#4C78A8", "#E45756", "#9D9DA1"])
    ax.set(title="FoG label distribution (samples)", xlabel="Sample-level label", ylabel="Number of samples")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, figure_dir / "fog_class_distribution.png")


def _plot_subject_classes(frame: pd.DataFrame, figure_dir: Path) -> None:
    plot_data = frame[["subjectID", "fog"]].copy()
    plot_data["fog_label"] = plot_data["fog"].map({0: "No FoG", 1: "FoG"}).fillna("Missing/other")
    table = plot_data.groupby(["subjectID", "fog_label"], dropna=True).size().unstack(fill_value=0)
    for label in ["No FoG", "FoG", "Missing/other"]:
        if label not in table:
            table[label] = 0
    fig, ax = plt.subplots(figsize=(10, 5))
    table[["No FoG", "FoG", "Missing/other"]].plot.bar(stacked=True, ax=ax, color=["#4C78A8", "#E45756", "#9D9DA1"])
    ax.set(title="Sample labels by subject", xlabel="Subject ID", ylabel="Number of samples")
    ax.legend(title="Label")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, figure_dir / "subject_class_distribution.png")


def _plot_subject_duration(durations: dict[str, float], figure_dir: Path) -> None:
    items = sorted(durations.items(), key=lambda item: int(item[0]))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar([key for key, _ in items], [value / 60 for _, value in items], color="#59A14F")
    ax.set(title="Recorded duration by subject", xlabel="Subject ID", ylabel="Recorded duration (minutes)")
    ax.tick_params(axis="x", rotation=0)
    _save(fig, figure_dir / "subject_recording_duration.png")


def _plot_event_durations(events: list[dict[str, Any]], figure_dir: Path) -> None:
    durations = [event["duration_seconds"] for event in events]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if durations:
        ax.hist(durations, bins=min(30, max(5, int(np.sqrt(len(durations))))), color="#E45756", edgecolor="white")
    else:
        ax.text(0.5, 0.5, "No labeled FoG events", ha="center", va="center", transform=ax.transAxes)
    ax.set(title="Annotated FoG event duration", xlabel="Duration (seconds)", ylabel="Number of events")
    _save(fig, figure_dir / "fog_event_duration_distribution.png")


def _plot_missing_channels(missing: dict[str, int], rows: int, figure_dir: Path) -> None:
    ordered = sorted(missing)
    rates = [100 * missing[name] / rows if rows else 0 for name in ordered]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(ordered, rates, color="#F28E2B")
    ax.set(title="Missing sensor-channel values", xlabel="Sensor channel", ylabel="Missing samples (%)")
    ax.tick_params(axis="x", rotation=60)
    _save(fig, figure_dir / "sensor_channel_missingness.png")


def _find_example(frame: pd.DataFrame, label: int, length: int, expected_dt: float) -> pd.DataFrame | None:
    for _, group in _valid_groups(frame):
        for segment in _segments(group, expected_dt):
            labels = segment["fog"].fillna(-1).to_numpy(dtype=np.int64)
            if label == 0:
                matches = np.flatnonzero(labels == 0)
                if len(matches) >= length:
                    start = int(matches[0])
                    return segment.iloc[start : start + length] if np.all(labels[start : start + length] == 0) else segment.iloc[start : start + 1]
            else:
                matches = np.flatnonzero(labels == 1)
                if len(matches):
                    center = int(matches[len(matches) // 2])
                    start = max(0, center - length // 2)
                    end = min(len(segment), start + length)
                    return segment.iloc[start:end]
    return None


def _plot_sample_signals(frame: pd.DataFrame, channels: list[str], figure_dir: Path, expected_dt: float, time_scale_to_seconds: float) -> None:
    for label, label_name in [(0, "no_fog"), (1, "fog")]:
        example = _find_example(frame, label, int(8 * NOMINAL_FS_HZ), expected_dt)
        if example is None or example.empty:
            continue
        origin = float(example["timestamp"].iloc[0])
        time_s = (example["timestamp"].to_numpy(dtype=float) - origin) * time_scale_to_seconds
        positions = ["ankleL", "ankleR", "back", "wrist"]
        for sensor, unit in [("acc", "g"), ("gyro", "degree/s")]:
            fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
            for ax, position in zip(axes, positions):
                selected = [c for c in channels if c.startswith(f"{position}_{sensor}_")]
                for channel in selected:
                    ax.plot(time_s, example[channel].to_numpy(dtype=float), linewidth=0.8, label=channel)
                ax.set_ylabel(position)
                ax.legend(loc="upper right", ncol=3, fontsize=7)
            sensor_name = "accelerometer" if sensor == "acc" else "gyroscope"
            fig.suptitle(f"Example {label_name.replace('_', ' ').title()} {sensor_name} signals")
            axes[-1].set_xlabel("Time from segment start (seconds)")
            fig.text(0.01, 0.5, f"Signal ({unit})", va="center", rotation="vertical")
            _save(fig, figure_dir / f"example_{label_name}_{sensor_name}.png")


def _plot_fog_boundaries(frame: pd.DataFrame, figure_dir: Path, expected_dt: float, time_scale_to_seconds: float) -> None:
    for _, group in _valid_groups(frame):
        for segment in _segments(group, expected_dt):
            fog_positions = np.flatnonzero(segment["fog"].fillna(-1).to_numpy(dtype=np.int64) == 1)
            if not len(fog_positions):
                continue
            first_run = np.split(fog_positions, np.flatnonzero(np.diff(fog_positions) != 1) + 1)[0]
            first, last = int(first_run[0]), int(first_run[-1])
            pad = int(3 * NOMINAL_FS_HZ)
            start, end = max(0, first - pad), min(len(segment), last + pad + 1)
            example = segment.iloc[start:end]
            times = (example["timestamp"].to_numpy(dtype=float) - float(example["timestamp"].iloc[0])) * time_scale_to_seconds
            t_start = (float(segment["timestamp"].iloc[first]) - float(example["timestamp"].iloc[0])) * time_scale_to_seconds
            t_end = (float(segment["timestamp"].iloc[last]) - float(example["timestamp"].iloc[0])) * time_scale_to_seconds
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            channels = [("ankleL_acc_x", "Accelerometer x (g)"), ("ankleL_gyro_x", "Gyroscope x (degree/s)")]
            for ax, (channel, label) in zip(axes, channels):
                if channel in example:
                    ax.plot(times, example[channel].to_numpy(dtype=float), linewidth=0.9)
                ax.axvline(t_start, color="#E45756", linestyle="--", label="FoG onset")
                ax.axvline(t_end, color="#4C78A8", linestyle="--", label="FoG offset")
                ax.axvspan(t_start, t_end, color="#E45756", alpha=0.15)
                ax.set_ylabel(label)
                ax.legend(loc="upper right")
            axes[-1].set_xlabel("Time from displayed segment start (seconds)")
            fig.suptitle(f"FoG event boundaries (subject {int(segment['subjectID'].iloc[0])})")
            _save(fig, figure_dir / "fog_event_boundaries.png")
            return
