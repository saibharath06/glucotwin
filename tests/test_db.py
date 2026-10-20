import sqlite3

import pytest

from glucotwin.config import SCHEMA_VERSION
from glucotwin.db import connect, init_db
from glucotwin.errors import SchemaVersionError


def _table_names(path):
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        return {r[0] for r in rows}
    finally:
        conn.close()


def test_init_creates_all_stage2_tables(tmp_path):
    path = tmp_path / "fresh.sqlite"
    version = init_db(path)
    assert version == SCHEMA_VERSION == 2
    assert {"patients", "clinical_records", "sensor_observations", "dataset_imports", "schema_version"} <= _table_names(path)


def test_init_is_idempotent(tmp_path):
    path = tmp_path / "twice.sqlite"
    assert init_db(path) == 2
    assert init_db(path) == 2  # second run must not fail or duplicate migrations
    conn = sqlite3.connect(path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0]
    finally:
        conn.close()
    assert count == 2  # one row per applied migration (v1, v2)


def test_init_creates_missing_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "db.sqlite"
    init_db(path)
    assert path.exists()


def test_newer_schema_is_refused(tmp_path):
    path = tmp_path / "future.sqlite"
    init_db(path)
    conn = sqlite3.connect(path)
    conn.execute("INSERT INTO schema_version (version, applied_at) VALUES (99, 'x')")
    conn.commit()
    conn.close()
    with pytest.raises(SchemaVersionError):
        init_db(path)


def test_foreign_keys_are_enforced(db_path):
    conn = connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO clinical_records (patient_id, record_type, value_text, recorded_at, provenance) "
                "VALUES ('GT-NOPE-01', 'diagnosis', 'x', '2026-01-01T00:00:00', 'p')"
            )
    finally:
        conn.close()


def test_unique_patient_timestamp_constraint(db_path):
    conn = connect(db_path)
    try:
        conn.execute(
            "INSERT INTO patients (patient_id, display_label, age, t2d_status, synthetic_status, created_at) "
            "VALUES ('GT-TEST-01', 'p', 50, 'unknown', 'synthetic', '2026-01-01T00:00:00')"
        )
        insert = (
            "INSERT INTO sensor_observations (patient_id, timestamp, glucose_value, unit, original_unit, "
            "source, quality_status) VALUES ('GT-TEST-01', '2026-01-01T00:00:00', 100, 'mg/dL', 'mg/dL', 's', 'valid')"
        )
        conn.execute(insert)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(insert)
    finally:
        conn.close()


@pytest.mark.parametrize(
    "statement",
    [
        # glucose outside the plausibility CHECK
        "INSERT INTO sensor_observations (patient_id, timestamp, glucose_value, unit, original_unit, source, quality_status) "
        "VALUES ('GT-TEST-01', '2026-01-01T00:00:00', 1000, 'mg/dL', 'mg/dL', 's', 'valid')",
        # invalid age
        "INSERT INTO patients (patient_id, display_label, age, t2d_status, synthetic_status, created_at) "
        "VALUES ('GT-TEST-02', 'p', 5, 'unknown', 'synthetic', 'x')",
        # unknown synthetic status
        "INSERT INTO patients (patient_id, display_label, age, t2d_status, synthetic_status, created_at) "
        "VALUES ('GT-TEST-03', 'p', 50, 'unknown', 'real_patient', 'x')",
    ],
)
def test_check_constraints_reject_bad_rows(db_path, statement):
    conn = connect(db_path)
    try:
        conn.execute(
            "INSERT INTO patients (patient_id, display_label, age, t2d_status, synthetic_status, created_at) "
            "VALUES ('GT-TEST-01', 'p', 50, 'unknown', 'synthetic', '2026-01-01T00:00:00')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(statement)
    finally:
        conn.close()
