# Quality Gates

- Environment: `.venv/bin/python -c 'import numpy,pandas,scipy,sklearn,torch,matplotlib,jupyterlab,pytest'`.
- Tests: `.venv/bin/python -m pytest`.
- EDA: `.venv/bin/python scripts/run_eda.py` with checked FoG-STAR files in `data/raw/`.
- Diff: `git diff --check`.
- Data safety: no raw/interim/processed data, model files, environment directories, or generated analysis artifacts in Git.
- Scientific gate: patient-level split; fit normalizers, selectors, and balancing only on training data; retain independent recording boundaries; cite only verified dataset label definitions.
