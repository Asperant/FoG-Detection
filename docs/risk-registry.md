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
