# Project Map

## Overview
Patient-level analysis of the FoG-STAR wearable IMU dataset for Freezing of Gait (FoG) research. Task 01 covers setup and data description only; training is out of scope.

## Stack
Python 3.12.12, NumPy, pandas, SciPy, scikit-learn, PyTorch, matplotlib, JupyterLab, pytest.

## Main folders
- `data/raw/`: Zenodo originals and local checksum manifest; never edit or commit.
- `data/interim/`, `data/processed/`: derived data; not committed.
- `src/fog_detection/`: importable project package.
- `scripts/`: reproducible download and EDA entry points.
- `tests/`: downloader and EDA contract tests.
- `artifacts/`: generated report, plots, and future models; not committed.
- `docs/`: dataset provenance and project quality context.

## High-risk areas
- Patient leakage: split by `subjectID` before windowing/model selection.
- Annotation interpretation: use the Zenodo record and actual value distributions; do not infer missing labels.
- Record continuity: never join windows across subject/session/task or timestamp gaps.
- Raw provenance: do not modify downloaded originals.

## Test focus
Checksum mismatch, interrupted download, schema/label validation, patient/session/task boundaries, missing/non-finite values, and EDA regeneration from real raw files.
