# Test Scenarios

1. Downloader verifies the DOI and skips a file only when size and checksum match.
2. Downloader rejects a corrupted existing file and replaces it only after a full validated download.
3. EDA accepts the documented schema and surfaces missing, non-finite, duplicate, and irregular timestamp values.
4. FoG events and recording segments do not cross subject/session/task or timestamp-gap boundaries.
5. EDA runs reproducibly on the downloaded dataset and writes numeric summaries plus labeled 300 DPI PNG figures.
6. Git staging excludes all downloaded data and generated artifacts.
7. Short internal sensor gaps are interpolated; long gaps and timestamp discontinuities break segments; windows never cross recording or signal-validity boundaries.
8. Filtering, 120-sample/30-stride labels, FFT/Freezing Index, zero-energy handling, and finite features follow explicit contracts.
9. Outer and validation partitions are patient-disjoint; each patient appears in exactly one external test fold.
10. mRMR quantiles and CNN channel z-score parameters are learned only from each training fold.
11. OOF predictions use identical window IDs for all three models and contain one prediction per window/model.
12. Synthetic end-to-end smoke exercises preprocessing, selection, splits, RF/CNN, and metrics without saving synthetic study outputs.
