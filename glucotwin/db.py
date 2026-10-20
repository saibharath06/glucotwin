"""SQLite connection handling and versioned schema migrations.

Migrations are applied in order inside a transaction. The schema is only ever
moved forward; a database newer than this code is refused rather than modified.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from glucotwin.config import SCHEMA_VERSION
from glucotwin.errors import SchemaVersionError

MIGRATIONS: dict[int, tuple[str, ...]] = {
    1: (
        """
        CREATE TABLE patients (
            patient_id       TEXT PRIMARY KEY CHECK (length(patient_id) BETWEEN 3 AND 40),
            display_label    TEXT NOT NULL CHECK (length(display_label) BETWEEN 1 AND 80),
            age              INTEGER NOT NULL CHECK (age BETWEEN 18 AND 110),
            sex              TEXT CHECK (sex IN ('female', 'male', 'other', 'unknown')),
            t2d_status       TEXT NOT NULL
                             CHECK (t2d_status IN ('type2_diabetes', 'no_diabetes_recorded', 'unknown')),
            synthetic_status TEXT NOT NULL
                             CHECK (synthetic_status IN ('synthetic', 'imported', 'simulated_integrated_cohort')),
            created_at       TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE clinical_records (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id  TEXT NOT NULL REFERENCES patients (patient_id) ON DELETE CASCADE,
            record_type TEXT NOT NULL CHECK (record_type IN (
                            'hba1c', 'fasting_glucose', 'egfr', 'ldl_cholesterol',
                            'bmi', 'diagnosis', 'medication')),
            value_num   REAL,
            value_text  TEXT,
            unit        TEXT,
            recorded_at TEXT NOT NULL,
            provenance  TEXT NOT NULL,
            CHECK (value_num IS NOT NULL OR value_text IS NOT NULL)
        )
        """,
        """
        CREATE INDEX ix_clinical_patient_type_time
            ON clinical_records (patient_id, record_type, recorded_at)
        """,
        """
        CREATE TABLE sensor_observations (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id     TEXT NOT NULL REFERENCES patients (patient_id) ON DELETE CASCADE,
            timestamp      TEXT NOT NULL CHECK (length(timestamp) = 19),
            glucose_value  REAL NOT NULL CHECK (glucose_value BETWEEN 20 AND 600),
            unit           TEXT NOT NULL CHECK (unit = 'mg/dL'),
            original_unit  TEXT NOT NULL CHECK (original_unit IN ('mg/dL', 'mmol/L')),
            source         TEXT NOT NULL,
            quality_status TEXT NOT NULL CHECK (quality_status IN ('valid', 'flagged')),
            UNIQUE (patient_id, timestamp)
        )
        """,
        """
        CREATE TABLE dataset_imports (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            source_name          TEXT NOT NULL,
            filename             TEXT,
            sha256               TEXT NOT NULL CHECK (length(sha256) = 64),
            license_note         TEXT NOT NULL,
            rows_received        INTEGER NOT NULL CHECK (rows_received >= 0),
            rows_stored          INTEGER NOT NULL CHECK (rows_stored >= 0),
            rows_already_present INTEGER NOT NULL CHECK (rows_already_present >= 0),
            rows_rejected        INTEGER NOT NULL CHECK (rows_rejected >= 0),
            imported_at          TEXT NOT NULL
        )
        """,
    ),
    # Version 2 (Stages A-C): forecasting, digital-twin state and provenance.
    # Purely additive: no existing table or row is modified.
    2: (
        """
        CREATE TABLE patient_provenance (
            patient_id  TEXT PRIMARY KEY REFERENCES patients (patient_id) ON DELETE CASCADE,
            generator   TEXT NOT NULL,
            seed        INTEGER,
            created_via TEXT NOT NULL,
            notes       TEXT
        )
        """,
        """
        CREATE TABLE model_evaluations (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            model_version    TEXT NOT NULL,
            evaluated_at     TEXT NOT NULL,
            evaluation_split TEXT NOT NULL CHECK (evaluation_split IN ('patient_holdout', 'temporal_check')),
            task             TEXT NOT NULL CHECK (task IN ('regression_120min', 'event_120min')),
            method           TEXT NOT NULL,
            n_samples        INTEGER NOT NULL CHECK (n_samples >= 0),
            n_patients       INTEGER NOT NULL CHECK (n_patients >= 0),
            metrics_json     TEXT NOT NULL,
            artifact_path    TEXT
        )
        """,
        """
        CREATE INDEX ix_model_evaluations_version ON model_evaluations (model_version)
        """,
        """
        CREATE TABLE predictions (
            id                     INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id             TEXT NOT NULL REFERENCES patients (patient_id) ON DELETE CASCADE,
            model_version          TEXT NOT NULL,
            input_cutoff           TEXT NOT NULL CHECK (length(input_cutoff) = 19),
            target_time            TEXT NOT NULL CHECK (length(target_time) = 19),
            horizon_min            INTEGER NOT NULL CHECK (horizon_min > 0),
            predicted_glucose      REAL NOT NULL,
            persistence_glucose    REAL NOT NULL,
            event_probability      REAL CHECK (event_probability IS NULL OR event_probability BETWEEN 0 AND 1),
            event_threshold_mg_dl  REAL NOT NULL,
            n_input_readings       INTEGER NOT NULL,
            features_json          TEXT NOT NULL,
            mode                   TEXT NOT NULL CHECK (mode IN ('replay', 'live')),
            created_at             TEXT NOT NULL,
            UNIQUE (patient_id, model_version, input_cutoff, horizon_min)
        )
        """,
        """
        CREATE INDEX ix_predictions_patient_cutoff ON predictions (patient_id, input_cutoff)
        """,
        """
        CREATE TABLE twin_states (
            patient_id            TEXT PRIMARY KEY REFERENCES patients (patient_id) ON DELETE CASCADE,
            twin_clock            TEXT NOT NULL,
            head_timestamp        TEXT,
            head_glucose          REAL,
            readings_processed    INTEGER NOT NULL DEFAULT 0,
            freshness             TEXT NOT NULL CHECK (freshness IN ('fresh', 'stale', 'no_data')),
            latest_prediction_id  INTEGER REFERENCES predictions (id) ON DELETE SET NULL,
            state_json            TEXT NOT NULL,
            updated_at            TEXT NOT NULL
        )
        """,
    ),
}


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with foreign-key enforcement and dict-like rows."""
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _current_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_version").fetchone()
    return int(row["v"])


def schema_version(db_path: str | Path) -> int:
    """Current schema version of an existing database (0 if uninitialised)."""
    conn = connect(db_path)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'"
        ).fetchone()
        return _current_version(conn) if exists else 0
    finally:
        conn.close()


def init_db(db_path: str | Path, target_version: int = SCHEMA_VERSION) -> int:
    """Create or upgrade the database to target_version. Returns the resulting version.

    target_version exists so tests can build an older schema and check that the
    upgrade preserves its data; applications always use the default.
    """
    if not 1 <= target_version <= SCHEMA_VERSION:
        raise ValueError(f"target_version must be between 1 and {SCHEMA_VERSION}")
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.isolation_level = None  # explicit BEGIN/COMMIT for each migration
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_version ("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        current = _current_version(conn)
        if current > SCHEMA_VERSION:
            raise SchemaVersionError(
                f"database schema v{current} is newer than this code (v{SCHEMA_VERSION})"
            )
        for version in sorted(MIGRATIONS):
            if version <= current or version > target_version:
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                for statement in MIGRATIONS[version]:
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                    (version, datetime.now(timezone.utc).isoformat(timespec="seconds")),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return _current_version(conn)
    finally:
        conn.close()
