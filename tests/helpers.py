"""Shared helpers for building CSV fixtures and loading demo data in tests."""

from __future__ import annotations

import textwrap
from datetime import datetime
from pathlib import Path

from glucotwin import repository
from glucotwin.db import connect
from glucotwin.ingestion.csv_loader import IngestionOptions
from glucotwin.ingestion.importer import commit_import, validate_csv_file
from glucotwin.synthetic.cgm import write_cgm_csv
from glucotwin.synthetic.cohort import DemoCohort

FIXED_NOW = datetime(2026, 6, 30, 12, 0, 0)  # fixed clock so future-timestamp tests are deterministic


def write_text(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
    return path


def options(**overrides) -> IngestionOptions:
    base = dict(source_name="test_source", license_note="test licence note", now=FIXED_NOW)
    base.update(overrides)
    return IngestionOptions(**base)


def load_cohort(db_path: Path, cohort: DemoCohort, work_dir: Path) -> None:
    """Insert profiles and records, then import CGM through the validation path."""
    conn = connect(db_path)
    try:
        with conn:
            for profile in cohort.profiles:
                repository.insert_patient(conn, profile, created_at=cohort.reference_date)
            repository.insert_clinical_records(conn, cohort.clinical_records)
    finally:
        conn.close()
    csv_path = write_cgm_csv(cohort.cgm, work_dir / "cohort_cgm.csv")
    result = validate_csv_file(db_path, csv_path, IngestionOptions(
        source_name="synthetic_cohort", license_note="synthetic", filename=csv_path.name,
    ))
    assert result.rows_rejected == 0, result.rejected_by_category()
    commit_import(db_path, result)
