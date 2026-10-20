"""Validation behaviour of the CSV ingestion pipeline. Every case is a real file on disk."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from glucotwin.errors import IngestionSchemaError
from glucotwin.ingestion import csv_loader
from glucotwin.ingestion.csv_loader import ingest_csv
from glucotwin.synthetic.cgm import apply_sensor_faults
from glucotwin.synthetic.cohort import build_demo_cohort
from tests.helpers import options, write_text

HEADER = "patient_id,timestamp,glucose_mg_dl,unit\n"


def _rows(*lines: str) -> str:
    return HEADER + "\n".join(lines) + "\n"


def _ingest(tmp_path, text, opts=None, expected=None, name="in.csv"):
    path = write_text(tmp_path / name, text)
    return ingest_csv(path, opts or options(), expected_patient_ids=expected)


# ---------- valid input and schema ----------

def test_clean_file_is_fully_accepted_and_sorted(tmp_path):
    result = _ingest(tmp_path, _rows(
        "GT-SYN-0001,2026-06-01T00:05:00,130,mg/dL",
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
        "GT-SYN-0001,2026-06-01T00:10:00,140,mg/dL",
    ))
    assert result.rows_received == 3
    assert result.rows_accepted == 3
    assert result.rows_rejected == 0
    assert result.out_of_order_rows == 1
    assert list(result.accepted["glucose_mg_dl"]) == [120.0, 130.0, 140.0]
    assert result.accounting_balances()


def test_sha256_is_recorded_for_provenance(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL"))
    assert len(result.sha256) == 64


def test_missing_required_column_gives_helpful_error(tmp_path):
    text = "patient_id,when,glucose_mg_dl\nGT-SYN-0001,2026-06-01T00:00:00,120\n"
    with pytest.raises(IngestionSchemaError) as info:
        _ingest(tmp_path, text)
    message = str(info.value)
    assert "timestamp" in message
    assert "Columns found" in message


def test_column_mapping_resolves_non_standard_headers(tmp_path):
    text = "Subject ID,Reading Time,Sensor Glucose\nGT-SYN-0001,2026-06-01 00:00,118\n"
    result = _ingest(tmp_path, text, options(column_mapping={
        "patient_id": "Subject ID", "timestamp": "Reading Time", "glucose": "Sensor Glucose",
    }))
    assert result.rows_accepted == 1
    assert result.column_map["glucose"] == "Sensor Glucose"


def test_mapping_to_nonexistent_column_is_rejected(tmp_path):
    with pytest.raises(IngestionSchemaError, match="not in the file"):
        _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL"),
                options(column_mapping={"glucose": "nope"}))


def test_unknown_canonical_field_in_mapping_is_rejected(tmp_path):
    with pytest.raises(IngestionSchemaError, match="unknown canonical field"):
        _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL"),
                options(column_mapping={"weight": "glucose_mg_dl"}))


def test_header_only_file_is_rejected(tmp_path):
    with pytest.raises(IngestionSchemaError, match="no data rows"):
        _ingest(tmp_path, HEADER)


def test_empty_file_is_rejected(tmp_path):
    with pytest.raises(IngestionSchemaError, match="empty"):
        _ingest(tmp_path, "   \n")


def test_non_csv_extension_is_rejected(tmp_path):
    path = write_text(tmp_path / "data.txt", _rows("GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL"))
    with pytest.raises(IngestionSchemaError, match=r"not a \.csv"):
        ingest_csv(path, options())


def test_oversized_file_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(csv_loader, "MAX_IMPORT_BYTES", 50)
    with pytest.raises(IngestionSchemaError, match="limit"):
        _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL"))


def test_file_like_object_with_directory_path_is_sanitised(tmp_path):
    buffer = io.BytesIO(_rows("GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL").encode())
    result = ingest_csv(buffer, options(filename="../../etc/evil.csv"))
    assert result.filename == "evil.csv"


# ---------- patient identifiers ----------

def test_default_patient_id_used_when_column_absent(tmp_path):
    text = "timestamp,glucose_mg_dl\n2026-06-01T00:00:00,120\n"
    result = _ingest(tmp_path, text, options(default_patient_id="GT-SYN-0009"))
    assert list(result.accepted["patient_id"]) == ["GT-SYN-0009"]


def test_missing_patient_column_without_default_is_rejected(tmp_path):
    text = "timestamp,glucose_mg_dl\n2026-06-01T00:00:00,120\n"
    with pytest.raises(IngestionSchemaError, match="no patient_id column"):
        _ingest(tmp_path, text)


def test_unregistered_patient_rows_are_rejected_not_imported(tmp_path):
    result = _ingest(tmp_path, _rows(
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
        "GT-SYN-0404,2026-06-01T00:00:00,120,mg/dL",
    ), expected={"GT-SYN-0001"})
    assert result.rows_accepted == 1
    assert result.rejected_by_category() == {"unknown_patient": 1}


def test_blank_patient_cell_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows(",2026-06-01T00:00:00,120,mg/dL"))
    assert result.rejected_by_category() == {"missing_patient_id": 1}


def test_malformed_patient_id_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows("bad id!,2026-06-01T00:00:00,120,mg/dL"))
    assert result.rejected_by_category() == {"invalid_patient_id": 1}


def test_sql_injection_patient_id_is_treated_as_data(tmp_path):
    payload = "GT-SYN-0001'; DROP TABLE patients;--"
    result = _ingest(tmp_path, _rows(f"{payload},2026-06-01T00:00:00,120,mg/dL"), expected={"GT-SYN-0001"})
    assert result.rows_accepted == 0
    assert result.rows_rejected == 1


# ---------- row-level validation ----------

def test_blank_glucose_is_rejected_and_not_imputed(tmp_path):
    result = _ingest(tmp_path, _rows(
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
        "GT-SYN-0001,2026-06-01T00:05:00,,mg/dL",
    ))
    assert result.rows_accepted == 1
    assert result.rejected_by_category() == {"missing_glucose": 1}
    assert result.accepted["timestamp"].iloc[0] == pd.Timestamp("2026-06-01T00:00:00")


def test_non_numeric_glucose_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,ERR,mg/dL"))
    assert result.rejected_by_category() == {"non_numeric_glucose": 1}


def test_non_finite_glucose_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,nan,mg/dL"))
    assert result.rejected_by_category() == {"non_numeric_glucose": 1}


def test_implausible_glucose_is_rejected_as_out_of_range(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,999,mg/dL"))
    assert result.rejected_by_category() == {"out_of_range": 1}


def test_mmol_value_in_plausible_range_is_accepted_after_conversion(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,5.5,mmol/L"))
    assert result.accepted["glucose_mg_dl"].iloc[0] == pytest.approx(99.1, abs=0.01)
    assert result.accepted["source"].iloc[0] == "import:test_source"


def test_unit_column_with_mmol_is_converted(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,7.0,mmol/L"))
    assert result.accepted["glucose_mg_dl"].iloc[0] == pytest.approx(126.1, abs=0.1)


def test_header_name_implies_mmol_when_no_unit_column(tmp_path):
    text = "patient_id,timestamp,glucose_mmol_l\nGT-SYN-0001,2026-06-01T00:00:00,6.0\n"
    result = _ingest(tmp_path, text)
    assert result.unit_mode == "header"
    assert result.accepted["glucose_mg_dl"].iloc[0] == pytest.approx(108.1, abs=0.1)


def test_unit_override_takes_precedence(tmp_path):
    text = "patient_id,timestamp,glucose_mg_dl\nGT-SYN-0001,2026-06-01T00:00:00,6.0\n"
    result = _ingest(tmp_path, text, options(unit_override="mmol/L"))
    assert result.unit_mode == "override"
    assert result.accepted["glucose_mg_dl"].iloc[0] == pytest.approx(108.1, abs=0.1)


def test_unknown_unit_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,120,g/L"))
    assert result.rejected_by_category() == {"unsupported_unit": 1}


def test_invalid_unit_override_fails_fast(tmp_path):
    with pytest.raises(IngestionSchemaError):
        _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL"), options(unit_override="furlongs"))


def test_invalid_timestamp_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,yesterday,120,mg/dL"))
    assert result.rejected_by_category() == {"invalid_timestamp": 1}


def test_blank_timestamp_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,,120,mg/dL"))
    assert result.rejected_by_category() == {"missing_timestamp": 1}


def test_future_timestamp_is_rejected(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2027-01-01T00:00:00,120,mg/dL"))
    assert result.rejected_by_category() == {"future_timestamp": 1}


def test_rejected_rows_keep_line_number_and_raw_values(tmp_path):
    result = _ingest(tmp_path, _rows(
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
        "GT-SYN-0001,2026-06-01T00:05:00,ERR,mg/dL",
    ))
    rejected = result.rejected[0]
    assert rejected.row_number == 3  # header is line 1
    assert rejected.raw["glucose_mg_dl"] == "ERR"


# ---------- duplicates and conflicts ----------

def test_identical_duplicate_is_dropped_and_counted(tmp_path):
    result = _ingest(tmp_path, _rows(
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
    ))
    assert result.rows_accepted == 1
    assert result.duplicate_rows_dropped == 1
    assert result.rows_rejected == 0
    assert result.accounting_balances()


def test_conflicting_duplicates_are_both_rejected(tmp_path):
    result = _ingest(tmp_path, _rows(
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
        "GT-SYN-0001,2026-06-01T00:00:00,180,mg/dL",
        "GT-SYN-0001,2026-06-01T00:05:00,130,mg/dL",
    ))
    assert result.rows_accepted == 1
    assert result.rejected_by_category() == {"conflicting_duplicate": 2}
    assert result.accounting_balances()


def test_same_timestamp_different_patients_is_not_a_duplicate(tmp_path):
    result = _ingest(tmp_path, _rows(
        "GT-SYN-0001,2026-06-01T00:00:00,120,mg/dL",
        "GT-SYN-0002,2026-06-01T00:00:00,180,mg/dL",
    ))
    assert result.rows_accepted == 2
    assert result.rows_rejected == 0


# ---------- accounting on a realistic messy export ----------

@pytest.fixture(scope="module")
def messy_fixture(tmp_path_factory):
    cohort = build_demo_cohort(n_patients=3, seed=11, days=3)
    frame, truth = apply_sensor_faults(cohort.cgm, np.random.default_rng(99))
    work = tmp_path_factory.mktemp("messy")
    path = work / "messy.csv"
    frame.to_csv(path, index=False)
    result = ingest_csv(path, options(), expected_patient_ids=set(p.patient_id for p in cohort.profiles))
    return result, truth


def test_messy_export_accounting_balances(messy_fixture):
    result, _ = messy_fixture
    assert result.accounting_balances()


def test_messy_export_reports_exactly_the_injected_faults(messy_fixture):
    result, truth = messy_fixture
    by_category = result.rejected_by_category()
    assert by_category.get("missing_glucose", 0) == truth["missing_glucose"]
    assert by_category.get("out_of_range", 0) == truth["out_of_range"]
    assert by_category.get("non_numeric_glucose", 0) == truth["non_numeric_glucose"]
    assert result.rows_accepted == truth["expected_accepted"]
    assert result.duplicate_rows_dropped == truth["duplicates_appended"]


def test_messy_export_detects_out_of_order_rows(messy_fixture):
    result, truth = messy_fixture
    assert result.out_of_order_rows > 0


def test_messy_export_accepted_data_is_sorted_and_unique(messy_fixture):
    result, _ = messy_fixture
    keys = list(zip(result.accepted["patient_id"], result.accepted["timestamp"]))
    assert len(keys) == len(set(keys))
    assert keys == sorted(keys)


def test_messy_export_gap_detection_finds_injected_gaps(messy_fixture):
    result, truth = messy_fixture
    assert sum(len(q.gaps) for q in result.quality) >= 1
    assert all(q.coverage_pct < 100.0 for q in result.quality if q.gaps)


# ---------- preview and quality ----------

def test_preview_returns_head_of_accepted_rows(tmp_path):
    result = _ingest(tmp_path, _rows(*[
        f"GT-SYN-0001,2026-06-01T00:{m:02d}:00,{100 + m},mg/dL" for m in range(0, 50, 5)
    ]))
    preview = result.preview(3)
    assert len(preview) == 3
    assert list(preview["glucose_mg_dl"]) == [100.0, 105.0, 110.0]


def test_clean_series_has_full_coverage_and_no_gaps(tmp_path):
    rows = [f"GT-SYN-0001,2026-06-01T{h:02d}:{m:02d}:00,120,mg/dL" for h in range(2) for m in range(0, 60, 5)]
    result = _ingest(tmp_path, _rows(*rows))
    quality = result.quality[0]
    assert quality.coverage_pct == 100.0
    assert quality.gaps == ()
    assert quality.median_interval_min == 5.0


def test_empty_accepted_result_has_no_quality_entries(tmp_path):
    result = _ingest(tmp_path, _rows("GT-SYN-0001,2026-06-01T00:00:00,ERR,mg/dL"))
    assert result.rows_accepted == 0
    assert result.quality == []
    assert result.accounting_balances()
