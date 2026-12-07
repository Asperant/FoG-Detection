#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python3 -m venv .bootstrap
.bootstrap/bin/python -m pip install --disable-pip-version-check --timeout 120 --retries 10 "uv==0.13.13"
UV_PYTHON_INSTALL_DIR="$ROOT/.python" .bootstrap/bin/uv python install 3.12.12
UV_PYTHON_INSTALL_DIR="$ROOT/.python" .bootstrap/bin/uv venv --clear --seed --python 3.12.12 .venv
.venv/bin/python -m pip install --timeout 120 --retries 10 -r requirements.lock
.venv/bin/python -m pip install --timeout 120 --retries 10 --no-deps -e .
