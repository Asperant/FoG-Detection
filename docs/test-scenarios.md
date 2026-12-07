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
13. Threshold and candidate selection consume validation data only; equal F1 ties follow the fixed deterministic rules.
14. The advanced cache resumes only when the saved run key matches and rejects stale output sets.
15. mRMR ranking is fitted on training indices only; cached pairwise redundancy gives the same deterministic ranking objective; feature-count ties choose smaller `k`.
16. Multi-scale CNN output shape, stable logits focal loss, and train-only CNN normalization/class weights are checked.
17. Sensor ablation retains the identical `window_id` set; coverage-only candidate window gains are reported separately and are not treated as model scores.
18. Ensemble weights are nonnegative, sum to one, and are selected only with validation predictions.
19. Event matching is one-to-one, uses the configured overlap threshold with a recorded 1e-9 fraction tolerance, maps sensor-invalid subsegments to their raw continuous time component, and resets at timestamp gaps.
20. Pooled OOF validation requires all 8,988 expected test window IDs exactly once per model/variant.
21. Advanced runs preserve baseline result and checkpoint SHA256 values and raw dataset checksums.
22. An event prediction is unscored only when at least 50% of its duration overlaps raw FoG events with under-50% processed coverage; mostly No-FoG predictions remain false alarms.
23. The pooled summary manifest lists missing required model variants and reports `partial` until every D4-D13 variant is present.
24. Model cost summaries use search totals that include candidate fits without adding the selected fit a second time.
25. D15 maps baseline windows by recording key and both timestamps, keeps stable IDs under raw-row permutation, separates sensor-specific coverage, and attributes low event support to missing channels, short filter segments, or grid edges.
26. Final evidence packaging uses an explicit aggregate allowlist, rejects subject/patient/participant identifier fields and per-window/per-event artifacts, records current test/checksum results, and verifies ZIP CRC and member uniqueness.
