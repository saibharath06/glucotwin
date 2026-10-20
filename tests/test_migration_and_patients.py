"""Schema v1 -> v2 migration keeps existing data; synthetic single-patient creation."""

import sqlite3
from datetime import datetime

import pytest

from glucotwin import repository
from glucotwin.db import connect, init_db, schema_version
from glucotwin.errors import DataValidationError, DuplicateRecordError
from glucotwin.synthetic.single import build_single_patient, create_single_patient
from tests.helpers import load_cohort

V2_TABLES = {"twin_states", "predictions", "model_evaluations", "patient_provenance"}


def tables(path):
    conn = sqlite3.connect(path)
    try:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def counts(path):
    conn = connect(path)
    try:
        return {t: repository.count_rows(conn, t) for t in ("patients", "clinical_records", "sensor_observations", "dataset_imports")}
    finally:
        conn.close()


def test_v1_database_upgrades_to_v2_without_losing_data(tmp_path, small_cohort):
    path = tmp_path / "old.sqlite"
    assert init_db(path, target_version=1) == 1
    assert not V2_TABLES & tables(path)
    load_cohort(path, small_cohort, tmp_path)
    before = counts(path)
    conn = connect(path)
    sample_before = repository.get_observations(conn, small_cohort.profiles[0].patient_id)
    conn.close()

    assert init_db(path) == 2
    assert schema_version(path) == 2
    assert V2_TABLES <= tables(path)
    assert counts(path) == before
    conn = connect(path)
    try:
        sample_after = repository.get_observations(conn, small_cohort.profiles[0].patient_id)
    finally:
        conn.close()
    assert sample_after.equals(sample_before)
    assert init_db(path) == 2  # idempotent


def test_invalid_target_version(tmp_path):
    with pytest.raises(ValueError):
        init_db(tmp_path / "x.sqlite", target_version=3)


def test_v2_constraints(db_path):
    conn = connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO model_evaluations (model_version, evaluated_at, evaluation_split, task, method, "
                "n_samples, n_patients, metrics_json) VALUES ('v', 't', 'random_split', 'regression_120min', 'm', 1, 1, '{}')"
            )
    finally:
        conn.close()


def test_single_patient_is_deterministic_and_validated():
    a = build_single_patient("GT-NEW-0001", "New", seed=3, days=2)
    b = build_single_patient("GT-NEW-0001", "New", seed=3, days=2)
    assert a.profile == b.profile and a.records == b.records and a.cgm.equals(b.cgm)
    assert len(a.cgm) == 2 * 288
    assert all(r.patient_id == "GT-NEW-0001" for r in a.records)
    with pytest.raises(DataValidationError):
        build_single_patient("x", "bad id", seed=1, days=2)
    with pytest.raises(DataValidationError):
        build_single_patient("GT-NEW-0002", "too long", seed=1, days=31)


def test_create_single_patient_writes_through_validation(db_path):
    p = build_single_patient("GT-NEW-0003", "Created", seed=9, days=1)
    summary = create_single_patient(db_path, p, created_at=datetime(2026, 7, 1))
    assert summary.rows_inserted == 288
    conn = connect(db_path)
    try:
        prov = repository.get_patient_provenance(conn, "GT-NEW-0003")
        assert prov["seed"] == 9
        assert repository.get_patient(conn, "GT-NEW-0003")["synthetic_status"] == "synthetic"
        assert repository.list_dataset_imports(conn)[-1]["source_name"] == "synthetic_single_patient"
    finally:
        conn.close()
    with pytest.raises(DuplicateRecordError):
        create_single_patient(db_path, p, created_at=datetime(2026, 7, 1))
