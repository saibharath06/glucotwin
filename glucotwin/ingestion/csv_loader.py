"""Strict CSV ingestion for CGM observations.

Nothing is discarded silently. Every input row ends up in exactly one of three
places: accepted, an identical duplicate that was dropped (counted), or rejected
with a category and a human-readable reason. The accounting invariant is:

    rows_received == rows_accepted + duplicate_rows_dropped + rows_rejected
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Union

import pandas as pd
from pydantic import ValidationError as PydanticValidationError

from glucotwin import units
from glucotwin.config import (
    CGM_SAMPLE_INTERVAL_MIN,
    GLUCOSE_MAX_MG_DL,
    GLUCOSE_MIN_MG_DL,
    MAX_IMPORT_BYTES,
)
from glucotwin.errors import DataValidationError, FutureTimestampError, IngestionSchemaError
from glucotwin.ingestion.quality import PatientQuality, compute_quality
from glucotwin.models import PATIENT_ID_BODY, SensorObservation
from glucotwin.timeutils import DB_TS_FORMAT, parse_timestamp, utc_now_naive

CANONICAL_FIELDS: tuple[str, ...] = ("patient_id", "timestamp", "glucose", "unit")
REQUIRED_FIELDS: tuple[str, ...] = ("timestamp", "glucose")

# Accepted header names per canonical field, matched case-insensitively after
# normalisation (spaces and hyphens become underscores). The first alias that
# is present in the file wins.
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "patient_id": ("patient_id", "patient", "subject_id", "patientid"),
    "timestamp": ("timestamp", "time", "datetime", "date_time", "reading_time", "timestamp_utc", "time_utc"),
    "glucose": ("glucose_mg_dl", "glucose_mmol_l", "glucose", "glucose_value", "sgv", "cgm_value", "value"),
    "unit": ("unit", "units", "glucose_unit"),
}

_PATIENT_ID_RE = re.compile(PATIENT_ID_BODY)
_VALID_COLUMNS = ["row_number", "patient_id", "timestamp", "glucose_mg_dl", "original_unit", "source", "_raw"]
ACCEPTED_COLUMNS = ["patient_id", "timestamp", "glucose_mg_dl", "original_unit", "source"]

PathOrBuffer = Union[str, Path, IO[bytes], IO[str]]


@dataclass(frozen=True)
class IngestionOptions:
    """User choices for one import. All fields are optional."""

    default_patient_id: str | None = None
    column_mapping: Mapping[str, str] | None = None
    unit_override: str | None = None
    source_name: str = "uploaded_csv"
    license_note: str = "Not specified by the uploader"
    filename: str | None = None
    now: datetime | None = None


@dataclass(frozen=True)
class RejectedRow:
    row_number: int
    category: str
    reason: str
    patient_id: str | None
    raw: dict[str, str]


@dataclass
class IngestionResult:
    source_name: str
    filename: str
    sha256: str
    license_note: str
    rows_received: int
    accepted: pd.DataFrame
    rejected: list[RejectedRow]
    duplicate_rows_dropped: int
    out_of_order_rows: int
    column_map: dict[str, str]
    unit_mode: str
    quality: list[PatientQuality]

    @property
    def rows_accepted(self) -> int:
        return len(self.accepted)

    @property
    def rows_rejected(self) -> int:
        return len(self.rejected)

    def rejected_by_category(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.rejected:
            counts[row.category] = counts.get(row.category, 0) + 1
        return dict(sorted(counts.items()))

    def accounting_balances(self) -> bool:
        return self.rows_received == self.rows_accepted + self.duplicate_rows_dropped + self.rows_rejected

    def preview(self, n: int = 20) -> pd.DataFrame:
        return self.accepted.head(n).reset_index(drop=True)


class _RowRejected(Exception):
    def __init__(self, category: str, reason: str, patient_id: str | None = None) -> None:
        super().__init__(reason)
        self.category = category
        self.reason = reason
        self.patient_id = patient_id


def _normalize_header(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def resolve_columns(columns: list[str], mapping: Mapping[str, str] | None = None) -> dict[str, str]:
    """Map canonical field names to actual file headers.

    A user-supplied mapping ({canonical: file_column}) takes precedence over aliases.
    """
    by_normalized: dict[str, str] = {}
    for column in columns:
        by_normalized.setdefault(_normalize_header(column), column)

    resolved: dict[str, str] = {}
    for canonical, file_column in (mapping or {}).items():
        if canonical not in CANONICAL_FIELDS:
            raise IngestionSchemaError(
                f"unknown canonical field {canonical!r}; expected one of {', '.join(CANONICAL_FIELDS)}"
            )
        key = _normalize_header(file_column)
        if key not in by_normalized:
            raise IngestionSchemaError(
                f"column mapping points {canonical!r} at {file_column!r}, which is not in the file. "
                f"Columns found: {', '.join(columns)}"
            )
        resolved[canonical] = by_normalized[key]

    for canonical, aliases in FIELD_ALIASES.items():
        if canonical in resolved:
            continue
        for alias in aliases:
            actual = by_normalized.get(alias)
            if actual is not None and actual not in resolved.values():
                resolved[canonical] = actual
                break

    missing = [f for f in REQUIRED_FIELDS if f not in resolved]
    if missing:
        expected = "; ".join(
            f"{f} (accepted headers: {', '.join(FIELD_ALIASES[f])})" for f in missing
        )
        raise IngestionSchemaError(
            f"required column(s) not found: {expected}. Columns found: {', '.join(columns)}. "
            "Use a column mapping if your file uses different names."
        )
    return resolved


def _read_bytes(source: PathOrBuffer, filename: str | None) -> tuple[bytes, str]:
    """Read a CSV from a path or file-like object, enforcing type and size limits."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        name = path.name
        if path.suffix.lower() != ".csv":
            raise IngestionSchemaError(f"{name!r} is not a .csv file")
        size = path.stat().st_size
        if size > MAX_IMPORT_BYTES:
            raise IngestionSchemaError(f"file is {size} bytes; the limit is {MAX_IMPORT_BYTES}")
        return path.read_bytes(), name

    raw_name = filename or getattr(source, "name", None) or "uploaded.csv"
    name = Path(str(raw_name)).name  # drop any directory components
    if Path(name).suffix.lower() != ".csv":
        raise IngestionSchemaError(f"{name!r} is not a .csv file")
    payload = source.read()
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    if len(data) > MAX_IMPORT_BYTES:
        raise IngestionSchemaError(f"file is {len(data)} bytes; the limit is {MAX_IMPORT_BYTES}")
    return data, name


def _parse_frame(data: bytes) -> pd.DataFrame:
    if not data.strip():
        raise IngestionSchemaError("the file is empty")
    try:
        frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise IngestionSchemaError("the file has no header row") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise IngestionSchemaError(f"the file could not be parsed as CSV: {exc}") from exc
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.empty:
        raise IngestionSchemaError("the file has a header but no data rows")
    return frame


def _cell(record: Mapping[str, Any], column: str | None) -> str:
    if column is None:
        return ""
    value = record.get(column)
    return "" if value is None else str(value).strip()


def _parse_row(
    record: Mapping[str, Any],
    columns: Mapping[str, str],
    options: IngestionOptions,
    header_unit: str,
    has_patient_column: bool,
    expected_patient_ids: set[str] | None,
    now: datetime,
) -> SensorObservation:
    patient_id = _cell(record, columns["patient_id"]) if has_patient_column else (options.default_patient_id or "")
    if not patient_id:
        raise _RowRejected("missing_patient_id", "patient_id is blank")
    if not _PATIENT_ID_RE.fullmatch(patient_id):
        raise _RowRejected("invalid_patient_id", f"patient_id {patient_id!r} has an invalid format", patient_id)
    if expected_patient_ids is not None and patient_id not in expected_patient_ids:
        raise _RowRejected("unknown_patient", f"patient_id {patient_id!r} is not registered", patient_id)

    ts_text = _cell(record, columns["timestamp"])
    if not ts_text:
        raise _RowRejected("missing_timestamp", "timestamp is blank", patient_id)
    try:
        timestamp = parse_timestamp(ts_text, now=now)
    except FutureTimestampError as exc:
        raise _RowRejected("future_timestamp", str(exc), patient_id) from exc
    except DataValidationError as exc:
        raise _RowRejected("invalid_timestamp", str(exc), patient_id) from exc

    glucose_text = _cell(record, columns["glucose"])
    if not glucose_text:
        raise _RowRejected("missing_glucose", "glucose value is blank (not imputed)", patient_id)
    try:
        glucose = float(glucose_text)
    except ValueError as exc:
        raise _RowRejected("non_numeric_glucose", f"glucose value {glucose_text!r} is not a number", patient_id) from exc
    if not math.isfinite(glucose):
        raise _RowRejected("non_numeric_glucose", f"glucose value {glucose_text!r} is not finite", patient_id)

    if options.unit_override:
        unit_text = options.unit_override
    else:
        row_unit = _cell(record, columns.get("unit"))
        unit_text = row_unit or header_unit
    try:
        canonical_unit = units.canonical_glucose_unit(unit_text)
    except DataValidationError as exc:
        raise _RowRejected("unsupported_unit", str(exc), patient_id) from exc

    glucose_mg_dl = units.glucose_to_mg_dl(glucose, canonical_unit)
    try:
        return SensorObservation(
            patient_id=patient_id,
            timestamp=timestamp,
            glucose_mg_dl=glucose_mg_dl,
            original_unit=canonical_unit,
            source=f"import:{options.source_name}",
        )
    except PydanticValidationError as exc:
        error = exc.errors()[0]
        if error["loc"] == ("glucose_mg_dl",):
            raise _RowRejected(
                "out_of_range",
                f"glucose {glucose_mg_dl:.1f} mg/dL is outside the plausible range "
                f"{GLUCOSE_MIN_MG_DL:.0f}-{GLUCOSE_MAX_MG_DL:.0f} mg/dL",
                patient_id,
            ) from exc
        raise _RowRejected("invalid_value", error["msg"], patient_id) from exc


def _process_rows(
    frame: pd.DataFrame,
    columns: Mapping[str, str],
    options: IngestionOptions,
    header_unit: str,
    has_patient_column: bool,
    expected_patient_ids: set[str] | None,
    now: datetime,
) -> tuple[list[dict[str, Any]], list[RejectedRow]]:
    valid: list[dict[str, Any]] = []
    rejected: list[RejectedRow] = []
    for index, record in enumerate(frame.to_dict(orient="records")):
        row_number = index + 2  # line 1 is the header
        raw = {str(k): ("" if v is None else str(v)) for k, v in record.items()}
        try:
            obs = _parse_row(record, columns, options, header_unit, has_patient_column, expected_patient_ids, now)
        except _RowRejected as exc:
            rejected.append(RejectedRow(row_number, exc.category, exc.reason, exc.patient_id, raw))
            continue
        valid.append(
            {
                "row_number": row_number,
                "patient_id": obs.patient_id,
                "timestamp": obs.timestamp,
                "glucose_mg_dl": obs.glucose_mg_dl,
                "original_unit": obs.original_unit,
                "source": obs.source,
                "_raw": raw,
            }
        )
    return valid, rejected


def _resolve_duplicates(valid: pd.DataFrame) -> tuple[pd.DataFrame, list[RejectedRow], int, int]:
    """Return (accepted, conflict_rejections, duplicates_dropped, out_of_order_count).

    Same patient and timestamp with glucose equal to the nearest mg/dL counts as an
    identical duplicate: the first copy is kept and later copies are counted.
    Same patient and timestamp with different glucose values is a conflict: all
    copies are rejected, because the correct value cannot be determined.
    """
    out_of_order = 0
    for _, group in valid.groupby("patient_id", sort=False):
        out_of_order += int((group["timestamp"].diff() < pd.Timedelta(0)).sum())

    work = valid.copy()
    work["_key"] = work["patient_id"] + "|" + work["timestamp"].dt.strftime(DB_TS_FORMAT)
    work["_g"] = work["glucose_mg_dl"].round(0)

    duplicated_mask = work.duplicated("_key", keep=False)
    conflict_keys: set[str] = set()
    if duplicated_mask.any():
        spread = work[duplicated_mask].groupby("_key")["_g"].nunique()
        conflict_keys = set(spread[spread > 1].index)
    conflict_mask = work["_key"].isin(conflict_keys)

    conflicts = [
        RejectedRow(
            row_number=int(row["row_number"]),
            category="conflicting_duplicate",
            reason=f"timestamp {row['timestamp']} for {row['patient_id']} appears more than once with different glucose values",
            patient_id=str(row["patient_id"]),
            raw=row["_raw"],
        )
        for _, row in work[conflict_mask].iterrows()
    ]

    kept = work[~conflict_mask]
    duplicates_dropped = int(kept.duplicated("_key", keep="first").sum())
    kept = kept.drop_duplicates("_key", keep="first")
    kept = kept.sort_values(["patient_id", "timestamp", "row_number"]).reset_index(drop=True)
    accepted = kept[ACCEPTED_COLUMNS].reset_index(drop=True)
    return accepted, conflicts, duplicates_dropped, out_of_order


def _empty_accepted() -> pd.DataFrame:
    frame = pd.DataFrame(columns=ACCEPTED_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["glucose_mg_dl"] = frame["glucose_mg_dl"].astype(float)
    return frame


def ingest_csv(
    source: PathOrBuffer,
    options: IngestionOptions | None = None,
    *,
    expected_patient_ids: set[str] | None = None,
) -> IngestionResult:
    """Validate a CSV and return the result. Nothing is written to the database here.

    expected_patient_ids: if given, rows for any other patient are rejected as unknown.
    """
    opts = options or IngestionOptions()
    if opts.unit_override is not None:
        try:
            units.canonical_glucose_unit(opts.unit_override)
        except DataValidationError as exc:
            raise IngestionSchemaError(str(exc)) from exc
    if opts.default_patient_id is not None and not _PATIENT_ID_RE.fullmatch(opts.default_patient_id):
        raise IngestionSchemaError(f"default_patient_id {opts.default_patient_id!r} is not a valid identifier")

    data, filename = _read_bytes(source, opts.filename)
    frame = _parse_frame(data)
    columns = resolve_columns(list(frame.columns), opts.column_mapping)
    has_patient_column = "patient_id" in columns
    if not has_patient_column and opts.default_patient_id is None:
        raise IngestionSchemaError(
            "the file has no patient_id column; choose the patient to import into "
            "(default_patient_id) or add a patient_id column"
        )

    glucose_header = columns["glucose"]
    header_unit = "mmol/L" if "mmol" in glucose_header.lower() else "mg/dL"
    if opts.unit_override:
        unit_mode = "override"
    elif "unit" in columns:
        unit_mode = "column"
    elif header_unit == "mmol/L":
        unit_mode = "header"
    else:
        unit_mode = "default"

    now = opts.now or utc_now_naive()
    valid_rows, row_rejections = _process_rows(
        frame, columns, opts, header_unit, has_patient_column, expected_patient_ids, now
    )

    if valid_rows:
        valid = pd.DataFrame(valid_rows, columns=_VALID_COLUMNS)
        valid["timestamp"] = pd.to_datetime(valid["timestamp"])
        accepted, conflict_rejections, duplicates_dropped, out_of_order = _resolve_duplicates(valid)
    else:
        accepted = _empty_accepted()
        conflict_rejections, duplicates_dropped, out_of_order = [], 0, 0

    rejected = sorted(row_rejections + conflict_rejections, key=lambda r: r.row_number)
    return IngestionResult(
        source_name=opts.source_name,
        filename=filename,
        sha256=hashlib.sha256(data).hexdigest(),
        license_note=opts.license_note,
        rows_received=len(frame),
        accepted=accepted,
        rejected=rejected,
        duplicate_rows_dropped=duplicates_dropped,
        out_of_order_rows=out_of_order,
        column_map=dict(columns),
        unit_mode=unit_mode,
        quality=compute_quality(accepted, interval_min=CGM_SAMPLE_INTERVAL_MIN),
    )
