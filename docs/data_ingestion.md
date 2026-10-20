# Data ingestion: formats, column mapping, and validation rules

This document describes how GlucoTwin accepts CGM (continuous glucose monitor) CSV files.
It applies to the production import path. Synthetic demo data reaches the database
through the same path.

## Canonical format

The simplest accepted file has four columns:

```
patient_id,timestamp,glucose_mg_dl,unit
GT-SYN-0001,2026-06-16T00:00:00,145,mg/dL
GT-SYN-0001,2026-06-16T00:05:00,147,mg/dL
```

| Column          | Required | Rules                                                                      |
|-----------------|----------|----------------------------------------------------------------------------|
| `timestamp`     | yes      | ISO 8601 with a time part. Examples: `2026-06-16T00:05:00`, `2026-06-16 00:05`, `2026-06-16T05:35:00+05:30`, `...Z`. Date-only values are rejected. |
| `glucose`       | yes      | Numeric. The unit comes from the `unit` column, the header, or an override. |
| `patient_id`    | no       | Required in the file, or supplied as a default patient in the import dialog. Format: letters, digits, `_` and `-`, 3 to 40 characters. |
| `unit`          | no       | `mg/dL` or `mmol/L`. If absent, the unit is inferred from the glucose header (a name containing `mmol` means mmol/L). Otherwise mg/dL. |

Accepted header spellings (case-insensitive; spaces and hyphens are read as underscores):

- `timestamp`: `timestamp`, `time`, `datetime`, `date_time`, `reading_time`, `timestamp_utc`, `time_utc`
- `glucose`: `glucose_mg_dl`, `glucose_mmol_l`, `glucose`, `glucose_value`, `sgv`, `cgm_value`, `value`
- `patient_id`: `patient_id`, `patient`, `subject_id`, `patientid`
- `unit`: `unit`, `units`, `glucose_unit`

## Column mapping

If a file uses other names, pass an explicit mapping from GlucoTwin field to file column:

```python
IngestionOptions(column_mapping={
    "patient_id": "Subject ID",
    "timestamp": "Reading Time",
    "glucose": "Sensor Glucose",
})
```

Mappings are checked first and must point at columns that exist. A mapping that names a
missing column is an error, not a silent fallback. Unknown GlucoTwin field names are also errors.

## Units

| Input           | Stored as | Conversion                                     |
|-----------------|-----------|------------------------------------------------|
| mg/dL           | mg/dL     | none                                           |
| mmol/L          | mg/dL     | × 18.0182 (molar mass of glucose ÷ 10)          |

Plausibility range for stored glucose: 20 to 600 mg/dL. This is a data-validation limit,
not a clinical threshold. A value outside it is rejected as `out_of_range`.

HbA1c in clinical records is normalised to NGSP percent. IFCC mmol/mol values are converted
with NGSP = 0.09148 × IFCC + 2.152.

## Timestamps

- Stored as naive UTC with second precision.
- Timezone-aware input is converted to UTC.
- Naive input is **assumed to be UTC**. Upload files in UTC, or include an offset, to avoid ambiguity.
- Timestamps more than 5 minutes after the import clock are rejected as `future_timestamp`.

## What happens to each row

Every row is placed in exactly one bucket:

1. **Accepted.** Stored after the import is committed.
2. **Duplicate, dropped and counted.** Same patient and timestamp with the same glucose (to the nearest mg/dL). The first copy is kept.
3. **Rejected, with a category and reason.** Returned with its line number and raw values.

Rejection categories:

| Category                | Meaning                                                         |
|-------------------------|-----------------------------------------------------------------|
| `missing_patient_id`    | patient_id cell is blank                                        |
| `invalid_patient_id`    | patient_id does not match the identifier format                 |
| `unknown_patient`       | patient is not registered in the database                       |
| `missing_timestamp`     | timestamp cell is blank                                         |
| `invalid_timestamp`     | timestamp cannot be parsed, or is date-only                     |
| `future_timestamp`      | timestamp is later than the import clock plus tolerance         |
| `missing_glucose`       | glucose cell is blank. **Not imputed.**                         |
| `non_numeric_glucose`   | glucose is text, NaN or infinity                                |
| `unsupported_unit`      | unit is neither mg/dL nor mmol/L                                |
| `out_of_range`          | converted glucose is outside 20 to 600 mg/dL                    |
| `invalid_value`         | any other model-level validation failure                        |
| `conflicting_duplicate` | same patient and timestamp, different glucose. **All copies rejected.** |

The accounting invariant is:

```
rows_received == rows_accepted + duplicate_rows_dropped + rows_rejected
```

The validator checks this invariant after every run. A failure would indicate a bug.

## Gaps, coverage, and ordering

- Rows may appear in any order. They are sorted by patient and timestamp. The number of out-of-order rows is reported.
- Gaps are intervals longer than 1.5 × 5 minutes. They are reported with start, end, and length. **Gaps are never filled.**
- Coverage is accepted readings divided by the number of 5-minute slots spanned (capped at 100%).

## Preview before commit

The import is two steps:

1. `validate_csv_file(db, path, options)` returns an `IngestionResult`. It writes nothing. Preview it with `result.preview()` and inspect `result.rejected`.
2. `commit_import(db, result)` writes all accepted rows and an audit record in one transaction. If any patient's rows cannot be written, nothing from that import is kept.

Re-importing an identical file stores zero new rows and reports the rest as already present.

## Provenance and licences

Each import records the source name, file name, SHA-256 of the file bytes, the licence note you supply,
and row counts. Each stored reading records its source (`import:<source_name>`) and the unit it was
originally recorded in.

GlucoTwin's code licence does not override restrictions on any dataset. Record the dataset's own
licence and access terms in the licence note at import time.

## Limits and safety checks

- Maximum file size: 50 MB.
- File extension must be `.csv`. A directory part in the filename is removed.
- The file must have a header row and at least one data row.
- Only UTF-8 (with or without BOM) is supported.
- Patient-data queries are always parameterised and scoped to one patient.
