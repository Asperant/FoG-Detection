# Quality Gates

- Environment: `.venv/bin/python -c 'import numpy,pandas,scipy,sklearn,torch,matplotlib,jupyterlab,pytest'`.
- Tests: `.venv/bin/python -m pytest`.
- EDA: `.venv/bin/python scripts/run_eda.py` with checked FoG-STAR files in `data/raw/`.
- Synthetic smoke: `.venv/bin/python scripts/smoke_pipeline.py` (not study evidence).
- Full experiment: `.venv/bin/python scripts/run_pipeline.py`; outputs stay under ignored `data/processed/` and `artifacts/`.
- Diff: `git diff --check`.
- Data safety: no raw/interim/processed data, model files, environment directories, or generated analysis artifacts in Git.
- Scientific gate: patient-level split; fit normalizers, selectors, and balancing only on training data; retain independent recording boundaries; cite only verified dataset label definitions.
- OOF gate: patient-disjoint train/validation/test; each subject is external test once; every model uses the same test windows exactly once.
- Reproducibility gate: verify preprocessing, feature, split, and fold-run cache keys before reuse.
