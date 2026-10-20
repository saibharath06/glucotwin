from datetime import datetime

import pytest

from glucotwin import repository
from glucotwin.db import connect
from glucotwin.errors import DuplicateRecordError, UnknownPatientError
from glucotwin.ingestion.importer import commit_import, validate_csv_file
from glucotwin.ingestion.csv_loader import IngestionOptions
from glucotwin.models import PatientProfile
from glucotwin.synthetic.cgm import write_cgm_csv
from tests.helpers import load_cohort

PATIENT_A = "GT-SYN-0001"
PATIENT_B = "GT-SYN-0002"


def _profile(pid):
    return PatientProfile(
        patient_id=pid, display_label=f"label {pid}", age=60,
        t2d_status="type2_diabetes", synthetic_status="synthetic",
    )


def test_insert_and_fetch_patient(db_path):
    conn = connect(db_path)
    try:
        with conn:
            repository.insert_patient(conn, _profile(PATIENT_A), created_at=datetime(2026, 1, 1))
        row = repository.get_patient(conn, PATIENT_A)
    finally:
        conn.close()
    assert row["patient_id"] == PATIENT_A
    assert row["synthetic_status"] == "synthetic"


def test_duplicate_patient_is_refused(db_path):
    conn = connect(db_path)
    try:
        with conn:
            repository.insert_patient(conn, _profile(PATIENT_A), created_at=datetime(2026, 1, 1))
        with pytest.raises(DuplicateRecordError):
            with conn:
                repository.insert_patient(conn, _profile(PATIENT_A), created_at=datetime(2026, 1, 1))
    finally:
        conn.close()


def test_observations_for_unknown_patient_are_refused(db_path):
    conn = connect(db_path)
    try:
        with pytest.raises(UnknownPatientError):
            with conn:
                repository.insert_observations(conn, "GT-NOPE-01", [])
    finally:
        conn.close()


def test_observation_rows_must_belong_to_named_patient(db_path):
    conn = connect(db_path)
    try:
        with conn:
            repository.insert_patient(conn, _profile(PATIENT_A), created_at=datetime(2026, 1, 1))
        row = (PATIENT_B, "2026-06-01T00:00:00", 100.0, "mg/dL", "mg/dL", "s", "valid")
        with pytest.raises(ValueError):
            with conn:
                repository.insert_observations(conn, PATIENT_A, [row])
    finally:
        conn.close()


def test_loaded_cohort_is_isolated_per_patient(db_path, small_cohort, tmp_path):
    load_cohort(db_path, small_cohort, tmp_path)
    conn = connect(db_path)
    try:
        ids = [p.patient_id for p in small_cohort.profiles]
        for pid in ids:
            frame = repository.get_observations(conn, pid)
            expected = small_cohort.cgm[small_cohort.cgm["patient_id"] == pid]
            assert len(frame) == len(expected)
        assert repository.get_observations(conn, "GT-NOPE-99").empty
    finally:
        conn.close()


def test_sql_injection_patient_id_returns_nothing(db_path, small_cohort, tmp_path):
    load_cohort(db_path, small_cohort, tmp_path)
    conn = connect(db_path)
    try:
        assert repository.get_observations(conn, "x' OR '1'='1").empty
        assert repository.get_patient(conn, "x' OR '1'='1") is None
        assert len(repository.list_patient_ids(conn)) == len(small_cohort.profiles)
    finally:
        conn.close()


def test_reimporting_same_file_does_not_double_count(db_path, small_cohort, tmp_path):
    load_cohort(db_path, small_cohort, tmp_path)
    csv_path = write_cgm_csv(small_cohort.cgm, tmp_path / "again.csv")
    result = validate_csv_file(db_path, csv_path, IngestionOptions(source_name="again", filename="again.csv"))
    summary = commit_import(db_path, result)
    assert summary.rows_inserted == 0
    assert summary.rows_already_present == len(small_cohort.cgm)
    conn = connect(db_path)
    try:
        total = conn.execute("SELECT COUNT(*) FROM sensor_observations").fetchone()[0]
    finally:
        conn.close()
    assert total == len(small_cohort.cgm)


def test_commit_is_atomic_when_a_patient_is_missing(db_path, tmp_path):
    """If one patient's rows cannot be written, nothing from that import is kept."""
    from tests.helpers import options, write_text

    conn = connect(db_path)
    try:
        with conn:
            repository.insert_patient(conn, _profile(PATIENT_A), created_at=datetime(2026, 1, 1))
    finally:
        conn.close()
    csv_path = write_text(tmp_path / "two.csv",
        "patient_id,timestamp,glucose_mg_dl\n"
        f"{PATIENT_A},2026-06-01T00:00:00,120\n"
        f"{PATIENT_B},2026-06-01T00:00:00,130\n")
    from glucotwin.ingestion.csv_loader import ingest_csv
    result = ingest_csv(csv_path, options(), expected_patient_ids=None)  # bypass DB check to force the failure
    with pytest.raises(UnknownPatientError):
        commit_import(db_path, result)
    conn = connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM sensor_observations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM dataset_imports").fetchone()[0] == 0
    finally:
        conn.close()


def test_dataset_import_is_recorded_with_provenance(db_path, small_cohort, tmp_path):
    load_cohort(db_path, small_cohort, tmp_path)
    conn = connect(db_path)
    try:
        imports = repository.list_dataset_imports(conn)
    finally:
        conn.close()
    assert len(imports) == 1
    assert imports[0]["license_note"] == "synthetic"
    assert len(imports[0]["sha256"]) == 64
    assert imports[0]["rows_stored"] == len(small_cohort.cgm)


def test_clinical_records_are_returned_in_time_order(db_path, small_cohort, tmp_path):
    load_cohort(db_path, small_cohort, tmp_path)
    conn = connect(db_path)
    try:
        pid = small_cohort.profiles[0].patient_id
        records = repository.get_clinical_records(conn, pid)
    finally:
        conn.close()
    times = [r["recorded_at"] for r in records]
    assert times == sorted(times)
    assert all(r["provenance"].startswith("synthetic:") for r in records)
