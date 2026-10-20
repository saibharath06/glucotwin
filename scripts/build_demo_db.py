#!/usr/bin/env python3
"""Build a local GlucoTwin demo database from fully synthetic data.

Steps: initialise the schema, insert the synthetic patients and clinical records,
write a clean synthetic CGM CSV, and import it through the production validation
path. A messy export is then written and validated (dry run only, not imported).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# Windows consoles may not use UTF-8; never crash on a non-ASCII character in a message.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from glucotwin import repository  # noqa: E402
from glucotwin.config import DEFAULT_DB_PATH, DEMO_DATA_DIR  # noqa: E402
from glucotwin.db import connect, init_db  # noqa: E402
from glucotwin.errors import GlucoTwinError  # noqa: E402
from glucotwin.ingestion.csv_loader import IngestionOptions  # noqa: E402
from glucotwin.ingestion.importer import commit_import, validate_csv_file  # noqa: E402
from glucotwin.synthetic.cgm import apply_sensor_faults, write_cgm_csv  # noqa: E402
from glucotwin.synthetic.cohort import build_demo_cohort  # noqa: E402
from glucotwin.synthetic.ehr import REFERENCE_DATE  # noqa: E402

LICENSE_NOTE = (
    "Fully synthetic output of the GlucoTwin generator. Not derived from any real person. "
    "Not clinical evidence."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--demo-dir", type=Path, default=DEMO_DATA_DIR)
    parser.add_argument(
        "--patients", type=int, default=24,
        help="number of synthetic patients (default 24; with 6 the patient-holdout model does not beat persistence)",
    )
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument("--reset", action="store_true", help="delete and rebuild the database")
    args = parser.parse_args(argv)

    if args.db.exists():
        if not args.reset:
            print(f"Database already exists at {args.db}. Re-run with --reset to rebuild it.", file=sys.stderr)
            return 1
        args.db.unlink()

    try:
        version = init_db(args.db)
        print(f"[1/5] Schema initialised at version {version}: {args.db}")

        cohort = build_demo_cohort(args.patients, args.seed, args.days)
        conn = connect(args.db)
        try:
            with conn:
                for profile in cohort.profiles:
                    repository.insert_patient(conn, profile, created_at=REFERENCE_DATE)
                    repository.upsert_patient_provenance(
                        conn, profile.patient_id,
                        generator="glucotwin.synthetic.cohort.build_demo_cohort",
                        seed=args.seed, created_via="scripts/build_demo_db.py",
                        notes=f"cohort of {args.patients} patients, {args.days} days of CGM",
                    )
                n_records = repository.insert_clinical_records(conn, cohort.clinical_records)
        finally:
            conn.close()
        print(f"[2/5] Inserted {len(cohort.profiles)} synthetic patients and {n_records} labelled clinical records")

        clean_csv = write_cgm_csv(cohort.cgm, args.demo_dir / f"cgm_synthetic_seed{args.seed}.csv")
        print(f"[3/5] Wrote synthetic CGM CSV: {clean_csv} ({len(cohort.cgm)} rows)")

        clean_options = IngestionOptions(
            source_name="synthetic_demo_cgm",
            license_note=LICENSE_NOTE,
            filename=clean_csv.name,
        )
        result = validate_csv_file(args.db, clean_csv, clean_options)
        if result.rows_rejected:
            print(f"Validation rejected {result.rows_rejected} rows in the clean demo file:", file=sys.stderr)
            for row in result.rejected[:10]:
                print(f"  line {row.row_number}: {row.category}: {row.reason}", file=sys.stderr)
            return 1
        summary = commit_import(args.db, result)
        print(
            f"[4/5] Imported clean demo CGM through the validation path: "
            f"{summary.rows_inserted} stored, {summary.rows_already_present} already present"
        )

        messy_df, truth = apply_sensor_faults(cohort.cgm, np.random.default_rng(args.seed + 1))
        messy_csv = args.demo_dir / f"cgm_messy_export_seed{args.seed}.csv"
        messy_df.to_csv(messy_csv, index=False)
        messy = validate_csv_file(
            args.db,
            messy_csv,
            IngestionOptions(
                source_name="synthetic_messy_export",
                license_note=LICENSE_NOTE,
                filename=messy_csv.name,
            ),
        )
        print(
            f"[5/5] Validated messy export (dry run, NOT imported): {messy.rows_received} rows received, "
            f"{messy.rows_accepted} accepted, {messy.duplicate_rows_dropped} duplicates dropped, "
            f"{messy.rows_rejected} rejected, {messy.out_of_order_rows} out-of-order rows"
        )
        print(f"      rejection categories: {messy.rejected_by_category()}")
        print(f"      injected faults (ground truth): {truth}")
        print(f"      accounting balances: {messy.accounting_balances()}")
        return 0
    except GlucoTwinError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
