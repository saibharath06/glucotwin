from datetime import datetime

import pytest
from pydantic import ValidationError

from glucotwin.errors import DataValidationError
from glucotwin.models import PatientProfile, SensorObservation, build_clinical_record

WHEN = datetime(2026, 1, 15, 9, 0)


def _profile(**overrides):
    base = dict(
        patient_id="GT-SYN-0001",
        display_label="Synthetic patient 01",
        age=55,
        sex="female",
        t2d_status="type2_diabetes",
        synthetic_status="synthetic",
    )
    base.update(overrides)
    return PatientProfile(**base)


def test_valid_patient_profile():
    assert _profile().patient_id == "GT-SYN-0001"


@pytest.mark.parametrize("bad_id", ["x", "bad id!", "a'; DROP TABLE patients;--", "../etc", ""])
def test_patient_id_format_is_enforced(bad_id):
    with pytest.raises(ValidationError):
        _profile(patient_id=bad_id)


def test_age_below_adult_range_rejected():
    with pytest.raises(ValidationError):
        _profile(age=17)


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        PatientProfile(
            patient_id="GT-SYN-0002", display_label="x", age=40, t2d_status="unknown",
            synthetic_status="synthetic", name="Real Name",
        )


def test_hba1c_is_normalised_to_percent():
    record = build_clinical_record(
        patient_id="GT-SYN-0001", record_type="hba1c", recorded_at=WHEN,
        provenance="test", value_num=48, unit="mmol/mol",
    )
    assert record.unit == "%"
    assert record.value_num == pytest.approx(6.54, abs=0.005)


def test_hba1c_out_of_plausible_range_rejected():
    with pytest.raises(DataValidationError):
        build_clinical_record(
            patient_id="GT-SYN-0001", record_type="hba1c", recorded_at=WHEN,
            provenance="test", value_num=45.0, unit="%",
        )


def test_fasting_glucose_in_mmol_is_converted_to_mg_dl():
    record = build_clinical_record(
        patient_id="GT-SYN-0001", record_type="fasting_glucose", recorded_at=WHEN,
        provenance="test", value_num=5.5, unit="mmol/L",
    )
    assert record.unit == "mg/dL"
    assert record.value_num == pytest.approx(99.1, abs=0.01)


def test_numeric_record_without_unit_rejected():
    with pytest.raises(DataValidationError):
        build_clinical_record(
            patient_id="GT-SYN-0001", record_type="bmi", recorded_at=WHEN,
            provenance="test", value_num=25.0, unit=None,
        )


def test_nan_clinical_value_rejected():
    with pytest.raises(DataValidationError):
        build_clinical_record(
            patient_id="GT-SYN-0001", record_type="bmi", recorded_at=WHEN,
            provenance="test", value_num=float("nan"), unit="kg/m2",
        )


def test_diagnosis_record_is_text_only():
    record = build_clinical_record(
        patient_id="GT-SYN-0001", record_type="diagnosis", recorded_at=WHEN,
        provenance="test", value_text="Type 2 diabetes mellitus",
    )
    assert record.value_num is None and record.unit is None


def test_text_record_with_numeric_value_rejected():
    with pytest.raises(DataValidationError):
        build_clinical_record(
            patient_id="GT-SYN-0001", record_type="medication", recorded_at=WHEN,
            provenance="test", value_num=5.0, value_text="metformin",
        )


def test_unknown_record_type_rejected():
    with pytest.raises(DataValidationError):
        build_clinical_record(
            patient_id="GT-SYN-0001", record_type="genome", recorded_at=WHEN, provenance="t", value_text="x",
        )


def test_sensor_observation_range_enforced():
    with pytest.raises(ValidationError):
        SensorObservation(
            patient_id="GT-SYN-0001", timestamp=WHEN, glucose_mg_dl=700,
            original_unit="mg/dL", source="s",
        )


def test_sensor_observation_rejects_timezone_aware_timestamp():
    from datetime import timezone

    with pytest.raises(ValidationError):
        SensorObservation(
            patient_id="GT-SYN-0001", timestamp=WHEN.replace(tzinfo=timezone.utc),
            glucose_mg_dl=100, original_unit="mg/dL", source="s",
        )
