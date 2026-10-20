"""Data access and session state shared by all pages.

Paths default to the project's data/ and models/ folders and can be overridden
with the GLUCOTWIN_DB_PATH and GLUCOTWIN_MODELS_DIR environment variables
(used by the test suite to point the app at a temporary database).
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from glucotwin import repository  # noqa: E402
from glucotwin.config import DEFAULT_DB_PATH, MODELS_DIR  # noqa: E402
from glucotwin.db import connect, init_db, schema_version  # noqa: E402
from glucotwin.ml.artifacts import Forecaster, ModelNotAvailableError, artifact_paths, read_sidecar  # noqa: E402
from glucotwin.twin.replay import ReplaySession  # noqa: E402
from glucotwin.twin.service import TwinService  # noqa: E402

BUILD_CMD = "python scripts/build_demo_db.py"
TRAIN_CMD = "python scripts/train_model.py"


def db_path() -> Path:
    return Path(os.environ.get("GLUCOTWIN_DB_PATH") or DEFAULT_DB_PATH)


def models_dir() -> Path:
    return Path(os.environ.get("GLUCOTWIN_MODELS_DIR") or MODELS_DIR)


def db_ready() -> tuple[bool, str]:
    """(ready, message). Upgrades an older schema in place; never creates demo data."""
    path = db_path()
    if not path.exists():
        return False, f"No database found at `{path}`."
    try:
        if schema_version(path) < 2:
            init_db(path)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        return False, f"The database at `{path}` could not be opened: {exc}"
    return True, ""


def query(fn, *args, **kwargs) -> Any:
    """Run a repository function on a short-lived connection."""
    conn = connect(db_path())
    try:
        return fn(conn, *args, **kwargs)
    finally:
        conn.close()


def write(fn, *args, **kwargs) -> Any:
    conn = connect(db_path())
    try:
        with conn:
            return fn(conn, *args, **kwargs)
    finally:
        conn.close()


@st.cache_resource(show_spinner=False)
def _load_forecaster(models: str, mtime: float) -> tuple[Forecaster | None, str | None]:
    try:
        return Forecaster.load(models), None
    except ModelNotAvailableError as exc:
        return None, str(exc)


def forecaster() -> tuple[Forecaster | None, str | None]:
    model_file, sidecar = artifact_paths(models_dir())
    if not model_file.exists() or not sidecar.exists():
        return None, "No trained model found."
    return _load_forecaster(str(models_dir()), model_file.stat().st_mtime)


def sidecar() -> dict[str, Any] | None:
    return read_sidecar(models_dir())


def service() -> TwinService:
    model, _ = forecaster()
    return TwinService(db_path(), model, mode="replay")


# --- Session state ------------------------------------------------------------


def selected_patient() -> str | None:
    return st.session_state.get("selected_patient")


def set_selected_patient(patient_id: str | None) -> None:
    st.session_state["selected_patient"] = patient_id


@st.cache_resource(show_spinner=False)
def _replay_registry(db: str) -> tuple[dict[str, ReplaySession], threading.Lock]:
    """One replay per patient per server process, shared by every browser tab.

    A twin is one object per patient; separate per-tab replays would feed the
    same stream twice.
    """
    return {}, threading.Lock()


def replay_for(patient_id: str) -> ReplaySession:
    """The shared replay session for a patient, rebuilt if the trained model changed."""
    replays, lock = _replay_registry(str(db_path()))
    model, _ = forecaster()
    version = model.model_version if model else None
    with lock:
        current = replays.get(patient_id)
        current_version = current.service.forecaster.model_version if current and current.service.forecaster else None
        if current is None or version != current_version:
            replays[patient_id] = ReplaySession(service(), patient_id, speed=current.speed if current else 1)
        return replays[patient_id]


def existing_replay(patient_id: str) -> ReplaySession | None:
    replays, _ = _replay_registry(str(db_path()))
    return replays.get(patient_id)


def patients() -> list[dict[str, Any]]:
    return query(repository.list_patients)


def patient(patient_id: str) -> dict[str, Any] | None:
    return query(repository.get_patient, patient_id)


def is_synthetic(row: dict[str, Any] | None) -> bool:
    return bool(row) and row["synthetic_status"] != "imported"
