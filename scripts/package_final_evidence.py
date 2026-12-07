"""Create a privacy-conscious, explicit-allowlist final evidence archive."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "artifacts/results/final_research"
FIGURES = ROOT / "artifacts/figures/final_research"
ZIP_PATH = FINAL / "FoG-Detection-Final-Evidence.zip"
PROTECTED_ROOTS = ("artifacts/results/advanced", "artifacts/models/advanced", "data/raw", "data/processed")
PROTECTED_MANIFEST = FINAL / "protected-artifact-checksums-before.sha256"

ACADEMIC_REQUIREMENTS = """# Initial Academic Requirements (Evidence Context)

Project: FoG-Detection, a patient-independent Freezing of Gait (FoG) classification study using wearable IMU data.

- Dataset: FoG-STAR, DOI [10.5281/zenodo.17838806](https://doi.org/10.5281/zenodo.17838806); the local source note records the exact snapshot and its timestamp-unit caveat.
- Binary target: FoG versus No-FoG, using accelerometer and gyroscope observations.
- Preprocessing target: 60 Hz; fourth-order Butterworth 0.5–20 Hz; 2-second/120-sample windows; 30-sample stride (75% overlap); minimum 50% FoG label share; permitted short-gap interpolation.
- Feature and model families: time/frequency features including FFT and Freezing Index; training-fold mRMR; Random Forest and 1D-CNN baselines.
- Evaluation: patient-level outer folds; normalization, feature selection, class weighting, hyperparameter selection, and threshold selection must not use the held-out test patients.
- Required measures: accuracy, precision, sensitivity/recall, specificity, F1, ROC-AUC, PR-AUC/AP, balanced accuracy, and confusion-count evidence.
- Scientific safeguards: keep raw source unchanged; compare models on shared windows; disclose missing data, class imbalance, fold variation, and limits on generalization.

This compact checklist records the original project requirements for interpreting the included evidence. It is not a substitute for an academic paper or presentation.
"""


def create_support_files() -> None:
    requirements_path = FINAL / "INITIAL_ACADEMIC_REQUIREMENTS.md"
    if not requirements_path.exists():
        requirements_path.write_text(ACADEMIC_REQUIREMENTS, encoding="utf-8")
    (FINAL / "D16-D18-status.json").write_text(
        json.dumps({
            "D16": {"status": "not_run", "reason": "The bounded Task 10 run completed the P0 evidence and D15 coverage work first; no sensor-specific model results are available."},
            "D17": {"status": "not_run", "reason": "No D16 sensor-model probabilities/checkpoints were produced; fusion performance was not measured."},
            "D18": {"status": "not_run", "reason": "No D17 fused predictions were produced; controlled sensor-loss inference scenarios were not evaluated."},
            "schematic": "adaptive-fusion-protocol-schematic.png is a method diagram only, not an evaluated result."
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    test_env = os.environ.copy()
    test_env["PYTHONPATH"] = "src:."
    test = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=test_env, text=True, capture_output=True
    )
    test_output = (test.stdout + test.stderr).strip()
    counts = re.search(r"(?:(\d+) passed)?(?:, )?(?:(\d+) failed)?", test_output.splitlines()[-1] if test_output else "")
    if test.returncode or counts is None or not counts.group(1):
        raise RuntimeError(f"Evidence tests failed or pytest summary was not parsed:\n{test_output}")
    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"], cwd=ROOT, env=test_env, text=True, capture_output=True
    )
    pip_output = (pip_check.stdout + pip_check.stderr).strip()
    if pip_check.returncode:
        raise RuntimeError(f"pip check failed:\n{pip_output}")
    protected = compare_protected_artifacts()
    (FINAL / "test-results.json").write_text(
        json.dumps({
            "command": f"PYTHONPATH=src:. {sys.executable} -m pytest -q",
            "status": "passed",
            "passed": int(counts.group(1)),
            "failed": int(counts.group(2) or 0),
            "pytest_summary": test_output.splitlines()[-1],
            "pip_check": pip_output,
            "protected_file_checksum_comparison": protected,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    log = subprocess.run(
        ["git", "log", "-12", "--format=%h %s"], cwd=ROOT, check=True, text=True, capture_output=True
    ).stdout
    (FINAL / "GIT_COMMIT_HISTORY.txt").write_text(log, encoding="utf-8")


def _manifest_for_current_files() -> list[str]:
    paths = [
        path
        for rel_root in PROTECTED_ROOTS
        for path in (ROOT / rel_root).rglob("*")
        if path.is_file()
    ]
    paths.sort(key=lambda path: path.relative_to(ROOT).as_posix())
    return [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}"
        for path in paths
    ]


def compare_protected_artifacts() -> str:
    if not PROTECTED_MANIFEST.exists():
        prior = Path("/tmp/fog_task10_before.sha256")
        if not prior.is_file():
            raise FileNotFoundError("Pre-task protected-artifact checksum manifest is unavailable")
        PROTECTED_MANIFEST.write_bytes(prior.read_bytes())
    expected = PROTECTED_MANIFEST.read_text(encoding="utf-8").splitlines()
    current = _manifest_for_current_files()
    if expected != current:
        raise RuntimeError("Protected data/results/checkpoint checksum manifest differs from its pre-task baseline")
    return f"matched {len(current)} protected files against the pre-task SHA-256 manifest"


def build_allowlist() -> list[Path]:
    relative_files = [
        "FINAL_RESULTS.md",
        "requirements.lock",
        "docs/dataset-source.md",
        "docs/project-map.md",
    ]
    final_files = [
        "INITIAL_ACADEMIC_REQUIREMENTS.md",
        "D16-D18-status.json",
        "test-results.json",
        "GIT_COMMIT_HISTORY.txt",
        "D1-D14-complete-metrics.csv",
        "D1-D14-fold-metrics.csv",
        "D1-D14-optimization-deltas.csv",
        "D1-D14-config-summary.json",
        "mrmr-selected-counts-by-fold.csv",
        "mrmr-feature-rankings.csv",
        "mrmr-feature-frequency.csv",
        "D15-sensor-coverage.csv",
        "D15-low-coverage-channel-patterns.json",
        "D15-low-coverage-event-causes.csv",
        "paired-patient-bootstrap.csv",
        "bootstrap-protocol.json",
        "validation-only-foldwise-model-selection.csv",
    ]
    d14_files = [
        "event_metrics.csv",
        "fog_sensitivity_by_activity.csv",
        "fog_sensitivity_by_duration.csv",
        "fog_sensitivity_by_severity.csv",
        "false_positive_events_by_activity.csv",
    ]
    paths = [ROOT / path for path in relative_files]
    paths.extend(FINAL / name for name in final_files)
    paths.extend(ROOT / "artifacts/results/advanced/D14_event_level" / name for name in d14_files)
    aggregate_figure_names = [
        "adaptive-fusion-protocol-schematic.png",
        "event-level-comparison.png",
        "model-complexity-performance.png",
        "model-family-comparison.png",
        "paired-bootstrap-intervals.png",
        "sensitivity-specificity-balance.png",
        "sensor-channel-event-coverage.png",
        "sensor-window-coverage.png",
    ]
    paths.extend(FIGURES / name for name in aggregate_figure_names)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing evidence files: " + ", ".join(str(p) for p in missing))
    return paths


def validate_archive(paths: list[Path]) -> None:
    forbidden_parts = ("sensor_data", "clinical", "oof_predictions", "per_patient", "event_details", "window_metadata", "split_manifest", ".npz", ".pt", ".pth", ".git")
    for path in paths:
        rel = path.relative_to(ROOT).as_posix().lower()
        if any(part in rel for part in forbidden_parts):
            raise AssertionError(f"Forbidden evidence path: {rel}")
        if path.suffix.lower() in {".npz", ".pt", ".pth"}:
            raise AssertionError(f"Model or window artifact cannot be packaged: {rel}")
    # Aggregate result tables must not contain subject identifiers.
    for path in paths:
        if path.suffix.lower() == ".csv":
            header = path.read_text(encoding="utf-8-sig").splitlines()[0]
            if any(_is_identity_key(column) for column in header.split(",")):
                raise AssertionError(f"Per-subject CSV cannot be packaged: {path.relative_to(ROOT)}")
        elif path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))

            def reject_identity_keys(value: object) -> None:
                if isinstance(value, dict):
                    for key, nested in value.items():
                        if _is_identity_key(str(key)):
                            raise AssertionError(f"Per-subject JSON key cannot be packaged: {path.relative_to(ROOT)}")
                        reject_identity_keys(nested)
                elif isinstance(value, list):
                    for nested in value:
                        reject_identity_keys(nested)

            reject_identity_keys(payload)


def _is_identity_key(value: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", value.lower())
    return any(token in compact for token in (
        "subjectid", "patientid", "participantid",
        "subjectidentifier", "patientidentifier", "participantidentifier",
    ))


def package() -> tuple[str, int]:
    create_support_files()
    paths = build_allowlist()
    validate_archive(paths)
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        bad = archive.testzip()
        if bad is not None:
            raise AssertionError(f"ZIP CRC failure: {bad}")
        names = archive.namelist()
        if len(names) != len(paths) or len(set(names)) != len(names):
            raise AssertionError("ZIP member count or uniqueness check failed")
        if any(any(part in name.lower() for part in ("sensor_data", "clinical", "oof_predictions", "per_patient", "event_details", "window_metadata", ".npz", ".pt", ".pth")) for name in names):
            raise AssertionError("ZIP contains a forbidden member")
    digest = hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest()
    (FINAL / "FoG-Detection-Final-Evidence.zip.sha256").write_text(f"{digest}  {ZIP_PATH.name}\n", encoding="ascii")
    return digest, len(paths)


if __name__ == "__main__":
    digest, count = package()
    print(f"ZIP verified: {ZIP_PATH} ({count} allowlisted files), SHA-256 {digest}")
