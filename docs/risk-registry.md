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
