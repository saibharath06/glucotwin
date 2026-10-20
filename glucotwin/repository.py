"""Parameterised persistence helpers.

Every query that touches patient data is scoped by patient_id. Callers own the
transaction boundary (use `with conn:` around a group of writes).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any

import pandas as pd

from glucotwin.errors import DuplicateRecordError, UnknownPatientError
from glucotwin.models import ClinicalRecord, PatientProfile
from glucotwin.timeutils import DB_TS_FORMAT

OBSERVATION_COLUMNS = ["timestamp", "glucose_mg_dl", "original_unit", "source", "quality_status"]


def to_db_timestamp(value: Any) -> str:
    """Format a datetime-like value using the database timestamp convention."""
    return pd.Timestamp(value).strftime(DB_TS_FORMAT)


def from_db_timestamp(text: str) -> datetime:
    return datetime.strptime(text, DB_TS_FORMAT)


def patient_exists(conn: sqlite3.Connection, patient_id: str) -> bool:
    row = conn.execute("SELECT 1 FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
    return row is not None


def _require_patient(conn: sqlite3.Connection, patient_id: str) -> None:
    if not patient_exists(conn, patient_id):
        raise UnknownPatientError(f"patient {patient_id!r} does not exist")


def insert_patient(conn: sqlite3.Connection, profile: PatientProfile, created_at: datetime) -> None:
    if patient_exists(conn, profile.patient_id):
        raise DuplicateRecordError(f"patient {profile.patient_id!r} already exists")
    conn.execute(
        "INSERT INTO patients (patient_id, display_label, age, sex, t2d_status, "
        "synthetic_status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            profile.patient_id,
            profile.display_label,
            profile.age,
            profile.sex,
            profile.t2d_status,
            profile.synthetic_status,
            to_db_timestamp(created_at),
        ),
    )


def get_patient(conn: sqlite3.Connection, patient_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
    return dict(row) if row is not None else None


def list_patient_ids(conn: sqlite3.Connection) -> list[str]:
    return [r["patient_id"] for r in conn.execute("SELECT patient_id FROM patients ORDER BY patient_id")]


def list_patients(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT p.*,
               (SELECT COUNT(*) FROM sensor_observations o WHERE o.patient_id = p.patient_id)
                   AS observation_count,
               (SELECT COUNT(*) FROM clinical_records c WHERE c.patient_id = p.patient_id)
                   AS clinical_record_count
        FROM patients p
        ORDER BY p.patient_id
        """
    ).fetchall()
    return [dict(r) for r in rows]


def insert_clinical_records(conn: sqlite3.Connection, records: Iterable[ClinicalRecord]) -> int:
    count = 0
    for record in records:
        _require_patient(conn, record.patient_id)
        conn.execute(
            "INSERT INTO clinical_records (patient_id, record_type, value_num, value_text, "
            "unit, recorded_at, provenance) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                record.patient_id,
                record.record_type,
                record.value_num,
                record.value_text,
                record.unit,
                to_db_timestamp(record.recorded_at),
                record.provenance,
            ),
        )
        count += 1
    return count


def get_clinical_records(conn: sqlite3.Connection, patient_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT record_type, value_num, value_text, unit, recorded_at, provenance "
        "FROM clinical_records WHERE patient_id = ? ORDER BY recorded_at, record_type, id",
        (patient_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def insert_observations(
    conn: sqlite3.Connection, patient_id: str, rows: Sequence[tuple[Any, ...]]
) -> tuple[int, int]:
    """Insert observations for one patient. Returns (inserted, already_present).

    Each row is (patient_id, timestamp, glucose_mg_dl, unit, original_unit, source,
    quality_status). Rows for any other patient are refused. Conflicts on
    (patient_id, timestamp) are skipped without touching the existing row.
    """
    _require_patient(conn, patient_id)
    if any(row[0] != patient_id for row in rows):
        raise ValueError("observation rows must all belong to the patient being written")
    before = conn.total_changes
    conn.executemany(
        "INSERT INTO sensor_observations (patient_id, timestamp, glucose_value, unit, "
        "original_unit, source, quality_status) VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (patient_id, timestamp) DO NOTHING",
        rows,
    )
    inserted = conn.total_changes - before
    return inserted, len(rows) - inserted


def get_observations(
    conn: sqlite3.Connection,
    patient_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Observations for one patient in time order, optionally within [start, end)."""
    sql = (
        "SELECT timestamp, glucose_value AS glucose_mg_dl, original_unit, source, quality_status "
        "FROM sensor_observations WHERE patient_id = ?"
    )
    params: list[Any] = [patient_id]
    if start is not None:
        sql += " AND timestamp >= ?"
        params.append(to_db_timestamp(start))
    if end is not None:
        sql += " AND timestamp < ?"
        params.append(to_db_timestamp(end))
    sql += " ORDER BY timestamp"
    rows = conn.execute(sql, params).fetchall()
    frame = pd.DataFrame([dict(r) for r in rows], columns=OBSERVATION_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format=DB_TS_FORMAT)
    frame["glucose_mg_dl"] = frame["glucose_mg_dl"].astype(float)
    return frame


def insert_dataset_import(
    conn: sqlite3.Connection,
    *,
    source_name: str,
    filename: str | None,
    sha256: str,
    license_note: str,
    rows_received: int,
    rows_stored: int,
    rows_already_present: int,
    rows_rejected: int,
    imported_at: datetime,
) -> int:
    cursor = conn.execute(
        "INSERT INTO dataset_imports (source_name, filename, sha256, license_note, rows_received, "
        "rows_stored, rows_already_present, rows_rejected, imported_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            source_name,
            filename,
            sha256,
            license_note,
            rows_received,
            rows_stored,
            rows_already_present,
            rows_rejected,
            to_db_timestamp(imported_at),
        ),
    )
    return int(cursor.lastrowid)


def list_dataset_imports(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM dataset_imports ORDER BY id").fetchall()
    return [dict(r) for r in rows]


# --- Schema v2: provenance ------------------------------------------------------


def upsert_patient_provenance(
    conn: sqlite3.Connection,
    patient_id: str,
    *,
    generator: str,
    seed: int | None,
    created_via: str,
    notes: str | None = None,
) -> None:
    _require_patient(conn, patient_id)
    conn.execute(
        "INSERT INTO patient_provenance (patient_id, generator, seed, created_via, notes) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT (patient_id) DO UPDATE SET "
        "generator = excluded.generator, seed = excluded.seed, "
        "created_via = excluded.created_via, notes = excluded.notes",
        (patient_id, generator, seed, created_via, notes),
    )


def get_patient_provenance(conn: sqlite3.Connection, patient_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM patient_provenance WHERE patient_id = ?", (patient_id,)
    ).fetchone()
    return dict(row) if row is not None else None


# --- Schema v2: observations helpers --------------------------------------------


def observation_span(conn: sqlite3.Connection, patient_id: str) -> dict[str, Any]:
    """Count and first/last timestamps of a patient's stored observations."""
    row = conn.execute(
        "SELECT COUNT(*) AS n, MIN(timestamp) AS first_ts, MAX(timestamp) AS last_ts "
        "FROM sensor_observations WHERE patient_id = ?",
        (patient_id,),
    ).fetchone()
    return {
        "n": int(row["n"]),
        "first": from_db_timestamp(row["first_ts"]) if row["first_ts"] else None,
        "last": from_db_timestamp(row["last_ts"]) if row["last_ts"] else None,
    }


def get_observation_at(conn: sqlite3.Connection, patient_id: str, timestamp: datetime) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT timestamp, glucose_value AS glucose_mg_dl, source, quality_status "
        "FROM sensor_observations WHERE patient_id = ? AND timestamp = ?",
        (patient_id, to_db_timestamp(timestamp)),
    ).fetchone()
    return dict(row) if row is not None else None


def count_rows(conn: sqlite3.Connection, table: str) -> int:
    allowed = {
        "patients", "clinical_records", "sensor_observations", "dataset_imports",
        "predictions", "twin_states", "model_evaluations", "patient_provenance",
    }
    if table not in allowed:
        raise ValueError(f"unknown table {table!r}")
    return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608 (whitelisted)


# --- Schema v2: model evaluations -----------------------------------------------


def insert_model_evaluation(
    conn: sqlite3.Connection,
    *,
    model_version: str,
    evaluated_at: datetime,
    evaluation_split: str,
    task: str,
    method: str,
    n_samples: int,
    n_patients: int,
    metrics: dict[str, Any],
    artifact_path: str | None,
) -> int:
    cursor = conn.execute(
        "INSERT INTO model_evaluations (model_version, evaluated_at, evaluation_split, task, method, "
        "n_samples, n_patients, metrics_json, artifact_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            model_version,
            to_db_timestamp(evaluated_at),
            evaluation_split,
            task,
            method,
            int(n_samples),
            int(n_patients),
            json.dumps(metrics, sort_keys=True),
            artifact_path,
        ),
    )
    return int(cursor.lastrowid)


def list_model_evaluations(
    conn: sqlite3.Connection, model_version: str | None = None
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM model_evaluations"
    params: list[Any] = []
    if model_version is not None:
        sql += " WHERE model_version = ?"
        params.append(model_version)
    sql += " ORDER BY id"
    out = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        item["metrics"] = json.loads(item.pop("metrics_json"))
        out.append(item)
    return out


def latest_model_version(conn: sqlite3.Connection) -> str | None:
    row = conn.execute(
        "SELECT model_version FROM model_evaluations ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return row["model_version"] if row is not None else None


# --- Schema v2: predictions -----------------------------------------------------


def insert_prediction(
    conn: sqlite3.Connection,
    *,
    patient_id: str,
    model_version: str,
    input_cutoff: datetime,
    target_time: datetime,
    horizon_min: int,
    predicted_glucose: float,
    persistence_glucose: float,
    event_probability: float | None,
    event_threshold_mg_dl: float,
    n_input_readings: int,
    features: dict[str, Any],
    mode: str,
    created_at: datetime,
) -> tuple[int, bool]:
    """Store a forecast. Returns (prediction_id, created).

    A forecast is identified by (patient, model version, input cutoff, horizon). The
    same inputs always give the same forecast, so a repeat is not stored twice.
    """
    _require_patient(conn, patient_id)
    before = conn.total_changes
    conn.execute(
        "INSERT INTO predictions (patient_id, model_version, input_cutoff, target_time, horizon_min, "
        "predicted_glucose, persistence_glucose, event_probability, event_threshold_mg_dl, "
        "n_input_readings, features_json, mode, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (patient_id, model_version, input_cutoff, horizon_min) DO NOTHING",
        (
            patient_id,
            model_version,
            to_db_timestamp(input_cutoff),
            to_db_timestamp(target_time),
            int(horizon_min),
            float(predicted_glucose),
            float(persistence_glucose),
            None if event_probability is None else float(event_probability),
            float(event_threshold_mg_dl),
            int(n_input_readings),
            json.dumps(features, sort_keys=True),
            mode,
            to_db_timestamp(created_at),
        ),
    )
    created = conn.total_changes > before
    row = conn.execute(
        "SELECT id FROM predictions WHERE patient_id = ? AND model_version = ? AND input_cutoff = ? "
        "AND horizon_min = ?",
        (patient_id, model_version, to_db_timestamp(input_cutoff), int(horizon_min)),
    ).fetchone()
    return int(row["id"]), created


def _prediction_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["features"] = json.loads(item.pop("features_json"))
    for key in ("input_cutoff", "target_time", "created_at"):
        item[key] = from_db_timestamp(item[key])
    return item


def get_prediction(conn: sqlite3.Connection, prediction_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    return _prediction_row(row) if row is not None else None


def list_predictions(
    conn: sqlite3.Connection,
    patient_id: str,
    *,
    up_to_cutoff: datetime | None = None,
    model_version: str | None = None,
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM predictions WHERE patient_id = ?"
    params: list[Any] = [patient_id]
    if up_to_cutoff is not None:
        sql += " AND input_cutoff <= ?"
        params.append(to_db_timestamp(up_to_cutoff))
    if model_version is not None:
        sql += " AND model_version = ?"
        params.append(model_version)
    sql += " ORDER BY input_cutoff, id"
    return [_prediction_row(r) for r in conn.execute(sql, params).fetchall()]


def delete_predictions(conn: sqlite3.Connection, patient_id: str) -> int:
    """Delete a patient's stored forecasts. Returns the number deleted."""
    conn.execute("UPDATE twin_states SET latest_prediction_id = NULL WHERE patient_id = ?", (patient_id,))
    cursor = conn.execute("DELETE FROM predictions WHERE patient_id = ?", (patient_id,))
    return int(cursor.rowcount)


# --- Schema v2: twin states -----------------------------------------------------


def upsert_twin_state(
    conn: sqlite3.Connection,
    patient_id: str,
    *,
    twin_clock: datetime,
    head_timestamp: datetime | None,
    head_glucose: float | None,
    readings_processed: int,
    freshness: str,
    latest_prediction_id: int | None,
    state: dict[str, Any],
    updated_at: datetime,
) -> None:
    _require_patient(conn, patient_id)
    conn.execute(
        "INSERT INTO twin_states (patient_id, twin_clock, head_timestamp, head_glucose, readings_processed, "
        "freshness, latest_prediction_id, state_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (patient_id) DO UPDATE SET twin_clock = excluded.twin_clock, "
        "head_timestamp = excluded.head_timestamp, head_glucose = excluded.head_glucose, "
        "readings_processed = excluded.readings_processed, freshness = excluded.freshness, "
        "latest_prediction_id = excluded.latest_prediction_id, state_json = excluded.state_json, "
        "updated_at = excluded.updated_at",
        (
            patient_id,
            to_db_timestamp(twin_clock),
            to_db_timestamp(head_timestamp) if head_timestamp is not None else None,
            head_glucose,
            int(readings_processed),
            freshness,
            latest_prediction_id,
            json.dumps(state, sort_keys=True, default=str),
            to_db_timestamp(updated_at),
        ),
    )


def get_twin_state(conn: sqlite3.Connection, patient_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM twin_states WHERE patient_id = ?", (patient_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["state"] = json.loads(item.pop("state_json"))
    item["twin_clock"] = from_db_timestamp(item["twin_clock"])
    item["updated_at"] = from_db_timestamp(item["updated_at"])
    if item["head_timestamp"]:
        item["head_timestamp"] = from_db_timestamp(item["head_timestamp"])
    return item


def delete_twin_state(conn: sqlite3.Connection, patient_id: str) -> None:
    conn.execute("DELETE FROM twin_states WHERE patient_id = ?", (patient_id,))
