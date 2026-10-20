#!/usr/bin/env bash
# GlucoTwin one-click setup and run for macOS and Linux.
# In the VS Code terminal run:  bash setup_and_run.sh
# Safe to run again: steps that are already done are skipped.
set -euo pipefail
cd "$(dirname "$0")"
echo
echo "================================================================"
echo "  GlucoTwin - research prototype, NOT a medical device"
echo "================================================================"

VENV_PY=".venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "[1/6] Creating a virtual environment in .venv ..."
  PY=""
  for candidate in python3.12 python3.13 python3.14 python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && \
       "$candidate" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
      PY="$candidate"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "ERROR: Python 3.11 or newer was not found. Install Python 3.12 from https://www.python.org/downloads/"
    exit 1
  fi
  echo "      using: $PY"
  "$PY" -m venv .venv
fi

echo "[2/6] Installing packages (first run takes a few minutes) ..."
if ! "$VENV_PY" -m pip install --disable-pip-version-check -q -r requirements.txt; then
  echo "      Full install failed; retrying without the optional SHAP package ..."
  "$VENV_PY" -m pip install --disable-pip-version-check -q -r requirements-core.txt
fi

if [ -f data/glucotwin.sqlite ]; then
  echo "[3/6] Demo database found: data/glucotwin.sqlite"
else
  echo "[3/6] Building the synthetic demo database ..."
  "$VENV_PY" scripts/build_demo_db.py
fi

if [ -f models/glucose_forecaster.joblib ]; then
  echo "[4/6] Trained model found: models/glucose_forecaster.joblib"
else
  echo "[4/6] Training the forecasting model ..."
  "$VENV_PY" scripts/train_model.py
fi

echo "[5/6] Terminal demo: replaying a held-out patient through the twin ..."
echo
if ! "$VENV_PY" scripts/demo_twin.py; then
  echo "      The saved model could not be used; retraining it ..."
  "$VENV_PY" scripts/train_model.py
  "$VENV_PY" scripts/demo_twin.py
fi

echo
echo "[6/6] Starting the app. Your browser opens at http://localhost:8501"
echo "      Press Ctrl+C in this terminal to stop it."
exec "$VENV_PY" -m streamlit run app/Home.py
