"""Validated domain schemas (Pydantic v2) and clinical unit handling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from glucotwin import units
from glucotwin.config import GLUCOSE_MAX_MG_DL, GLUCOSE_MIN_MG_DL
from glucotwin.errors import DataValidationError

PATIENT_ID_BODY = r"[A-Za-z0-9][A-Za-z0-9_-]{2,39}"
PATIENT_ID_PATTERN = f"^{PATIENT_ID_BODY}$"

SexValue = Literal["female", "male", "other", "unknown"]
T2DStatus = Literal["type2_diabetes", "no_diabetes_recorded", "unknown"]
SyntheticStatus = Literal["synthetic", "imported", "simulated_integrated_cohort"]
RecordType = Literal[
    "hba1c", "fasting_glucose", "egfr", "ldl_cholesterol", "bmi", "diagnosis", "medication"
]
OriginalUnit = Literal["mg/dL", "mmol/L"]


class PatientProfile(BaseModel):
    """Static, de-identified patient profile. No names or contact details are stored."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    patient_id: str = Field(pattern=PATIENT_ID_PATTERN)
    display_label: str = Field(min_length=1, max_length=80)
    age: int = Field(ge=18, le=110)
    sex: SexValue | None = None
    t2d_status: T2DStatus
    synthetic_status: SyntheticStatus


@dataclass(frozen=True)
class _ClinicalSpec:
    canonical_unit: str | None
    accepted_unit_keys: frozenset[str]
    numeric: bool
    low: float | None = None
    high: float | None = None


# Canonical units after normalisation, the accepted input units, and plausible ranges.
CLINICAL_SPECS: dict[str, _ClinicalSpec] = {
    "hba1c": _ClinicalSpec("%", frozenset({"%", "percent", "ngsp", "mmol/mol", "ifcc"}), True, 3.0, 20.0),
    "fasting_glucose": _ClinicalSpec("mg/dL", frozenset({"mg/dl", "mgdl", "mmol/l"}), True, 40.0, 400.0),
    "egfr": _ClinicalSpec("mL/min/1.73m2", frozenset({"ml/min/1.73m2"}), True, 0.0, 200.0),
    "ldl_cholesterol": _ClinicalSpec("mg/dL", frozenset({"mg/dl", "mgdl"}), True, 10.0, 500.0),
    "bmi": _ClinicalSpec("kg/m2", frozenset({"kg/m2", "kg/m^2"}), True, 10.0, 90.0),
    "diagnosis": _ClinicalSpec(None, frozenset(), False),
    "medication": _ClinicalSpec(None, frozenset(), False),
}


class ClinicalRecord(BaseModel):
    """One historical clinical fact. Numeric records use canonical units only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    patient_id: str = Field(pattern=PATIENT_ID_PATTERN)
    record_type: RecordType
    value_num: float | None = Field(default=None, allow_inf_nan=False)
    value_text: str | None = Field(default=None, min_length=1, max_length=200)
    unit: str | None = None
    recorded_at: datetime
    provenance: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _check_shape_and_range(self) -> ClinicalRecord:
        spec = CLINICAL_SPECS[self.record_type]
        if spec.numeric:
            if self.value_num is None or self.value_text is not None:
                raise ValueError(f"{self.record_type} requires a numeric value_num only")
            if self.unit != spec.canonical_unit:
                raise ValueError(
                    f"{self.record_type} must be stored in {spec.canonical_unit!r}, got {self.unit!r}"
                )
            if not (spec.low <= self.value_num <= spec.high):  # type: ignore[operator]
                raise ValueError(
                    f"{self.record_type} value {self.value_num} is outside the plausible "
                    f"range {spec.low}-{spec.high} {spec.canonical_unit}"
                )
        else:
            if self.value_text is None or self.value_num is not None:
                raise ValueError(f"{self.record_type} requires value_text only")
            if self.unit is not None:
                raise ValueError(f"{self.record_type} records do not carry a unit")
        if self.recorded_at.tzinfo is not None:
            raise ValueError("recorded_at must be a naive UTC datetime")
        return self


def build_clinical_record(
    *,
    patient_id: str,
    record_type: str,
    recorded_at: datetime,
    provenance: str,
    value_num: float | None = None,
    value_text: str | None = None,
    unit: str | None = None,
) -> ClinicalRecord:
    """Normalise raw input (units included) and validate it into a ClinicalRecord."""
    spec = CLINICAL_SPECS.get(record_type)
    if spec is None:
        raise DataValidationError(f"unknown clinical record type {record_type!r}")
    try:
        if not spec.numeric:
            if value_num is not None:
                raise DataValidationError(f"{record_type} is a text record and must not carry a numeric value")
            return ClinicalRecord(
                patient_id=patient_id,
                record_type=record_type,  # type: ignore[arg-type]
                value_text=value_text,
                recorded_at=recorded_at,
                provenance=provenance,
            )
        if value_num is None:
            raise DataValidationError(f"{record_type} requires a numeric value")
        if unit is None or units.unit_key(unit) not in spec.accepted_unit_keys:
            raise DataValidationError(
                f"unsupported unit {unit!r} for {record_type}; "
                f"accepted: {sorted(spec.accepted_unit_keys)}"
            )
        if record_type == "hba1c":
            converted = units.hba1c_to_ngsp_percent(value_num, unit)
        elif record_type == "fasting_glucose":
            converted = units.glucose_to_mg_dl(value_num, unit)
        else:
            converted = units.finite_float(value_num, record_type)
        return ClinicalRecord(
            patient_id=patient_id,
            record_type=record_type,  # type: ignore[arg-type]
            value_num=converted,
            unit=spec.canonical_unit,
            recorded_at=recorded_at,
            provenance=provenance,
        )
    except ValidationError as exc:
        raise DataValidationError(exc.errors()[0]["msg"]) from exc


class SensorObservation(BaseModel):
    """One accepted CGM reading in canonical units (mg/dL)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    patient_id: str = Field(pattern=PATIENT_ID_PATTERN)
    timestamp: datetime
    glucose_mg_dl: float = Field(
        ge=GLUCOSE_MIN_MG_DL, le=GLUCOSE_MAX_MG_DL, allow_inf_nan=False
    )
    original_unit: OriginalUnit
    source: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _naive_utc(self) -> SensorObservation:
        if self.timestamp.tzinfo is not None:
            raise ValueError("timestamp must be a naive UTC datetime")
        return self
