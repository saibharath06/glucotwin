"""Two-step import: validate (preview-able, no writes), then commit atomically."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from glucotwin import repository
from glucotwin.db import connect
from glucotwin.ingestion.csv_loader import IngestionOptions, IngestionResult, PathOrBuffer, ingest_csv
from glucotwin.timeutils import utc_now_naive


@dataclass(frozen=True)
class CommitSummary:
    import_id: int
    rows_inserted: int
    rows_already_present: int
    patients: tuple[str, ...]


def validate_csv_file(
    db_path: str | Path,
    source: PathOrBuffer,
    options: IngestionOptions | None = None,
) -> IngestionResult:
    """Validate a CSV against the patients currently in the database. Writes nothing."""
    conn = connect(db_path)
    try:
        expected = set(repository.list_patient_ids(conn))
    finally:
        conn.close()
    return ingest_csv(source, options, expected_patient_ids=expected)


def commit_import(
    db_path: str | Path,
    result: IngestionResult,
    *,
    imported_at: datetime | None = None,
) -> CommitSummary:
    """Write accepted observations and an audit row in one transaction.

    Existing (patient, timestamp) pairs are skipped and counted, so re-importing
    the same file does not double-count readings.
    """
    conn = connect(db_path)
    try:
        with conn:
            inserted_total = 0
            present_total = 0
            patients: list[str] = []
            for patient_id, group in result.accepted.groupby("patient_id", sort=True):
                rows = [
                    (
                        str(patient_id),
                        repository.to_db_timestamp(row.timestamp),
                        float(row.glucose_mg_dl),
                        "mg/dL",
                        str(row.original_unit),
                        str(row.source),
                        "valid",
                    )
                    for row in group.itertuples(index=False)
                ]
                inserted, present = repository.insert_observations(conn, str(patient_id), rows)
                inserted_total += inserted
                present_total += present
                patients.append(str(patient_id))
            import_id = repository.insert_dataset_import(
                conn,
                source_name=result.source_name,
                filename=result.filename,
                sha256=result.sha256,
                license_note=result.license_note,
                rows_received=result.rows_received,
                rows_stored=inserted_total,
                rows_already_present=present_total,
                rows_rejected=result.rows_rejected,
                imported_at=imported_at or utc_now_naive(),
            )
    finally:
        conn.close()
    return CommitSummary(
        import_id=import_id,
        rows_inserted=inserted_total,
        rows_already_present=present_total,
        patients=tuple(patients),
    )
