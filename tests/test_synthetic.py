from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from glucotwin.models import PatientProfile
from glucotwin.synthetic.cgm import (
    CANONICAL_CGM_COLUMNS,
    adag_mean_glucose_mg_dl,
    apply_sensor_faults,
    generate_cgm_series,
)
from glucotwin.synthetic.cohort import build_demo_cohort
from glucotwin.synthetic.ehr import REFERENCE_DATE, generate_synthetic_ehr


# ---------- EHR ----------

def test_ehr_is_deterministic_for_a_seed():
    a = generate_synthetic_ehr(10, seed=3)
    b = generate_synthetic_ehr(10, seed=3)
    assert [p.profile for p in a] == [p.profile for p in b]
    assert [p.records for p in a] == [p.records for p in b]


def test_different_seeds_give_different_cohorts():
    a = generate_synthetic_ehr(10, seed=3)
    b = generate_synthetic_ehr(10, seed=4)
    assert [p.profile.age for p in a] != [p.profile.age for p in b]


def test_ids_are_synthetic_prefixed_and_unique():
    patients = generate_synthetic_ehr(25, seed=1)
    ids = [p.profile.patient_id for p in patients]
    assert len(set(ids)) == 25
    assert all(i.startswith("GT-SYN-") for i in ids)


def test_all_records_are_labelled_synthetic():
    for patient in generate_synthetic_ehr(15, seed=2):
        for record in patient.records:
            assert record.provenance.startswith("synthetic:")


def test_diagnosis_is_after_age_18_and_before_reference():
    for patient in generate_synthetic_ehr(40, seed=5):
        age = patient.profile.age
        for record in patient.records:
            assert record.recorded_at <= REFERENCE_DATE
            if record.record_type == "diagnosis":
                earliest = REFERENCE_DATE - timedelta(days=(age - 18) * 365.25 + 1)
                assert record.recorded_at >= earliest


def test_t2d_patients_have_diagnosis_and_no_diagnosis_patients_do_not():
    for patient in generate_synthetic_ehr(40, seed=5):
        types = {r.record_type for r in patient.records}
        if patient.profile.t2d_status == "type2_diabetes":
            assert "diagnosis" in types
        else:
            assert "diagnosis" not in types and "medication" not in types


def test_missing_measurements_are_absent_not_invented():
    patients = generate_synthetic_ehr(60, seed=8)
    hba1c_counts = [sum(r.record_type == "hba1c" for r in p.records) for p in patients]
    assert min(hba1c_counts) == 0  # some patients have no HbA1c on file
    assert all(c <= 1 for c in hba1c_counts)
    for patient in patients:
        for record in patient.records:
            assert record.value_num is None or np.isfinite(record.value_num)


def test_recorded_hba1c_stays_close_to_latent_value():
    for patient in generate_synthetic_ehr(30, seed=9):
        for record in patient.records:
            if record.record_type == "hba1c":
                assert abs(record.value_num - patient.latent_hba1c_pct) <= 0.5


def test_ehr_rejects_zero_patients():
    with pytest.raises(ValueError):
        generate_synthetic_ehr(0, seed=1)


# ---------- CGM ----------

def test_cgm_has_exact_five_minute_spacing_and_expected_length():
    rng = np.random.default_rng(1)
    frame = generate_cgm_series("GT-SYN-0001", 150, REFERENCE_DATE - timedelta(days=2), days=2, rng=rng)
    assert len(frame) == 2 * 288
    deltas = frame["timestamp"].diff().dropna().unique()
    assert list(deltas) == [pd.Timedelta(minutes=5)]


def test_cgm_values_are_integer_and_within_clip_range():
    rng = np.random.default_rng(2)
    frame = generate_cgm_series("GT-SYN-0001", 150, REFERENCE_DATE - timedelta(days=3), days=3, rng=rng)
    assert frame["glucose_mg_dl"].between(40, 400).all()
    assert (frame["glucose_mg_dl"] == frame["glucose_mg_dl"].round()).all()
    assert frame["glucose_mg_dl"].isna().sum() == 0


def test_cgm_mean_matches_adag_target_within_tolerance():
    hba1c = 7.5
    target = adag_mean_glucose_mg_dl(hba1c)
    rng = np.random.default_rng(3)
    frame = generate_cgm_series("GT-SYN-0001", target, REFERENCE_DATE - timedelta(days=14), days=14, rng=rng)
    assert frame["glucose_mg_dl"].mean() == pytest.approx(target, abs=3.0)


def test_cgm_series_starts_at_midnight():
    rng = np.random.default_rng(4)
    frame = generate_cgm_series("GT-SYN-0001", 150, datetime(2026, 6, 10, 15, 37), days=1, rng=rng)
    assert frame["timestamp"].iloc[0] == pd.Timestamp("2026-06-10T00:00:00")


def test_cgm_generation_is_deterministic():
    make = lambda: generate_cgm_series("GT-SYN-0001", 150, REFERENCE_DATE - timedelta(days=2), 2, np.random.default_rng(5))
    pd.testing.assert_frame_equal(make(), make())


def test_adag_mapping_known_points():
    assert adag_mean_glucose_mg_dl(7.0) == pytest.approx(154.2, abs=0.05)
    assert adag_mean_glucose_mg_dl(6.0) == pytest.approx(125.5, abs=0.1)


def test_generate_rejects_zero_days():
    with pytest.raises(ValueError):
        generate_cgm_series("GT-SYN-0001", 150, REFERENCE_DATE, days=0, rng=np.random.default_rng(1))


# ---------- cohort ----------

def test_cohort_is_labelled_as_simulated_integrated():
    cohort = build_demo_cohort(n_patients=4, seed=21, days=2)
    assert all(p.synthetic_status == "simulated_integrated_cohort" for p in cohort.profiles)
    assert all(isinstance(p, PatientProfile) for p in cohort.profiles)


def test_cohort_has_cgm_for_every_patient_and_canonical_columns():
    cohort = build_demo_cohort(n_patients=4, seed=21, days=2)
    assert list(cohort.cgm.columns) == list(CANONICAL_CGM_COLUMNS)
    assert set(cohort.cgm["patient_id"]) == {p.patient_id for p in cohort.profiles}


def test_cohort_is_deterministic():
    a = build_demo_cohort(n_patients=3, seed=42, days=2)
    b = build_demo_cohort(n_patients=3, seed=42, days=2)
    pd.testing.assert_frame_equal(a.cgm, b.cgm)
    assert a.clinical_records == b.clinical_records


def test_cohort_exposes_assumptions_for_documentation():
    cohort = build_demo_cohort(n_patients=2, seed=1, days=1)
    assert any("synthetic" in a.lower() for a in cohort.assumptions)
    assert any("ADAG" in a for a in cohort.assumptions)


# ---------- fault injection ----------

def test_fault_injection_ground_truth_matches_frame_shape():
    cohort = build_demo_cohort(n_patients=2, seed=6, days=3)
    faulted, truth = apply_sensor_faults(cohort.cgm, np.random.default_rng(6))
    assert len(faulted) == truth["expected_rows_received"]
    assert truth["missing_glucose"] == int(round(0.01 * (truth["rows_in_clean_export"] - truth["gap_rows_removed"])))
    assert set(faulted.columns) == set(CANONICAL_CGM_COLUMNS)


def test_fault_injection_is_deterministic():
    cohort = build_demo_cohort(n_patients=2, seed=6, days=3)
    a, ta = apply_sensor_faults(cohort.cgm, np.random.default_rng(6))
    b, tb = apply_sensor_faults(cohort.cgm, np.random.default_rng(6))
    pd.testing.assert_frame_equal(a, b)
    assert ta == tb
