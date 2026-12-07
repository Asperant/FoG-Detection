# Risk Registry

## R1 — Patient leakage
- Category: data integrity / evaluation
- Impact: invalid subject-independent performance estimates
- Likelihood: medium
- Mitigation: split by participant before derived windows; assert disjoint `subjectID` sets.
- Status: watching

## R2 — Dataset annotation or documentation mismatch
- Category: data integrity
- Impact: incorrect labels or clinical interpretation
- Likelihood: medium
- Mitigation: compare official Zenodo metadata, supplied notebook/docs, and observed values; preserve unresolved contradictions in the report.
- Status: watching

## R3 — Record-boundary leakage
- Category: data integrity
- Impact: windows may combine unrelated tasks, sessions, or discontinuous samples
- Likelihood: medium
- Mitigation: use subject/session/task and measured timestamp gaps as independent boundaries.
- Status: watching

## R4 — Clinical/sensor data committed accidentally
- Category: privacy / release
- Impact: unintended redistribution of source data or derived records
- Likelihood: low
- Mitigation: ignore raw and derived directories; inspect staged paths before each commit.
- Status: watching

## R5 — Timestamp interpretation and offline filtering
- Category: scientific validity
- Impact: incorrect absolute timing interpretation or overclaiming real-time capability
- Likelihood: medium
- Mitigation: treat timestamps as seconds only as an explicit inference from the observed 60 Hz interval; describe `sosfiltfilt` results as offline/non-causal.
- Status: watching

## R6 — Class imbalance and subject heterogeneity
- Category: evaluation
- Impact: accuracy can hide missed FoG events and performance can vary substantially by patient
- Likelihood: high
- Mitigation: class-weighted models, report sensitivity/specificity/F1/AP, pooled OOF metrics, and patient results against a majority-class baseline.
- Status: watching

## R7 — Previously inspected outer folds
- Category: evaluation / scientific validity
- Impact: advanced model selection can overfit the already viewed external folds; reported metrics are not an untouched external estimate.
- Likelihood: high
- Mitigation: label Task 09 exploratory, keep every new selection rule validation-only, and recommend a new independent cohort for confirmatory evaluation.
- Status: disclosed

## R8 — Heterogeneous model probability calibration
- Category: model selection
- Impact: validation-selected soft-voting weights can favor an overconfident component and may not transfer across patients.
- Likelihood: medium
- Mitigation: keep a small fixed weight grid, select weights only on validation, report component results and calibration limitation.
- Status: watching

## R9 — Offline event timing
- Category: scientific validity
- Impact: window post-processing and `sosfiltfilt` can make offline onset offsets look like real-time latency.
- Likelihood: medium
- Mitigation: keep smoothing causal within each segment, report onset differences as offline quantities, and state that raw filtering remains non-causal.

## R10 — Sensor coverage mistaken for sensor performance
- Category: scientific validity / data coverage
- Impact: higher event support for one sensor configuration could be misreported as better FoG detection or clinical substitutability.
- Likelihood: medium
- Mitigation: report D15 as coverage-only, preserve the shared baseline identity set, and require sensor-specific model evaluation before making performance claims.
- Status: disclosed; D16–D18 models were not run in Task 10.
