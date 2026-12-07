# Project Map

## Overview
Patient-level analysis of the FoG-STAR wearable IMU dataset for Freezing of Gait (FoG) research. The repository includes checksum-verified acquisition, descriptive analysis, boundary-aware preprocessing, fold-local features/selection, and patient-wise RF/CNN evaluation.

## Stack
Python 3.12.12, NumPy, pandas, SciPy, scikit-learn, PyTorch, matplotlib, JupyterLab, pytest.

## Main folders
- `data/raw/`: Zenodo originals and local checksum manifest; never edit or commit.
- `data/interim/`, `data/processed/`: derived data; not committed.
- `src/fog_detection/`: importable project package.
- `scripts/`: reproducible download and EDA entry points.
- `src/fog_detection/preprocessing.py`: missing-value handling, filtering, coverage-based sensor selection, and windows.
- `src/fog_detection/features.py`: deterministic time/frequency features and Freezing Index.
- `src/fog_detection/selection.py`: training-fold-only quantile MI mRMR-MID.
- `src/fog_detection/models.py`: Random Forest and 1D-CNN training.
- `src/fog_detection/evaluation.py`, `experiment.py`: patient splits, metrics, OOF checks, caches, and plots.
- `scripts/run_pipeline.py`: cached five-fold training and evaluation entry point.
- `tests/`: downloader and EDA contract tests.
- `artifacts/`: generated report, plots, and future models; not committed.
- `docs/`: dataset provenance and project quality context.

## High-risk areas
- Patient leakage: split by `subjectID` before windowing/model selection.
- Annotation interpretation: use the Zenodo record and actual value distributions; do not infer missing labels.
- Record continuity: never join windows across subject/session/task or timestamp gaps.
- Raw provenance: do not modify downloaded originals.
- Timestamp units: raw docs say milliseconds but the observed step is consistent with seconds at 60 Hz; this remains a provisional assumption.
- Offline filtering: `sosfiltfilt` is zero-phase and non-causal; results do not describe real-time prediction.

## Test focus
Checksum mismatch, interrupted download, schema/label validation, patient/session/task boundaries, missing/non-finite values, EDA regeneration, training-only transformations, and exactly-once OOF predictions.
