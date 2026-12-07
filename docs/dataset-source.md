# FoG-STAR Dataset Source

- Record: [FoG-STAR, versioned Zenodo record](https://zenodo.org/records/17838806)
- DOI: [10.5281/zenodo.17838806](https://doi.org/10.5281/zenodo.17838806)
- Concept DOI: [10.5281/zenodo.16989601](https://doi.org/10.5281/zenodo.16989601)
- Published: 2025-12-06. The checked-in local manifest records download snapshot version 2 (`updated: 2026-09-22`); the current Zenodo page shows version 3. The local files remain tied to their recorded version-2 sizes and MD5 checksums and are not silently replaced when Zenodo changes.
- License declared in Zenodo metadata: CC BY 4.0 ([terms](https://creativecommons.org/licenses/by/4.0/)).
- Download source: Zenodo API `https://zenodo.org/api/records/17838806` and per-file `links.self` endpoints.

The downloader verifies the DOI and the exact size and MD5 checksum supplied by the record. It downloads the listed files (sensor CSV, clinical CSV, example notebook, README text, and environment YAML) under `data/raw/`, and writes a local `download_manifest.json`. Raw files and derived outputs are ignored by Git.

The official record describes 22 people with Parkinson's disease, 4 IMUs (ankle left/right, back, wrist), 3-axis acceleration in g and angular velocity in degrees/second, nominal 60 Hz timestamps, activity and FoG labels, FoG severity, and subject/session/task IDs. It defines `activity` codes 1–7 as Walking, Sit, Stand, Sit-to-Stand, Stand-to-Sit, Turn Right, and Turn Left; `fog_severity` codes 1–3 as Shuffling, Trembling, and Akinesia; and `taskID` as a separate 1–7 task taxonomy. Activity and severity are used only for post-hoc error analysis, never as model inputs.

Task 01 EDA found two documentation conflicts: the local Zenodo snapshot bundles a `README.txt` claiming package version 3.0, and the timestamp column's observed median step is about `0.01667` while the record describes milliseconds. The observed step corresponds to 60 Hz when interpreted as seconds, matching the stated sampling rate. Durations and plots therefore use seconds inferred from the data and explicitly flag the unit conflict. Confirm timestamp semantics with the dataset authors before using absolute time values in later processing.

The bundled Jupyter notebook was inspected statically and not executed. Its event helper scans labels without grouping by subject/session/task, so it can join separate recordings; Task 01 uses the boundary-aware EDA implementation in `src/fog_detection/eda.py` instead.

The current record page confirms the activity, severity, sensor, and task code definitions: [FoG-STAR on Zenodo](https://zenodo.org/records/17838806). The project preserves the local snapshot's manifest and does not claim its downloaded bytes are version 3.
