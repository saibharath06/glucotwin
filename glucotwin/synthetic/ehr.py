"""Synthetic, internally consistent EHR generator.

All profiles are fictional. Patient IDs use the GT-SYN- prefix and are not derived
from any real identifier. Measurements are missing with some probability, and a
missing measurement is simply absent: no value is ever invented for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from glucotwin.models import ClinicalRecord, PatientProfile, SyntheticStatus, build_clinical_record

REFERENCE_DATE = datetime(2026, 6, 30, 0, 0, 0)
ID_PREFIX = "GT-SYN-"
SECOND_AGENTS: tuple[str, ...] = ("sitagliptin", "empagliflozin", "dapagliflozin", "glimepiride")


@dataclass(frozen=True)
class SyntheticPatient:
    profile: PatientProfile
    records: tuple[ClinicalRecord, ...]
    # Generator-internal ground truth used only to drive the synthetic CGM model.
    # It is never written as an EHR measurement.
    latent_hba1c_pct: float


def generate_synthetic_ehr(
    n_patients: int,
    seed: int,
    *,
    reference_date: datetime = REFERENCE_DATE,
    synthetic_status: SyntheticStatus = "synthetic",
) -> list[SyntheticPatient]:
    """Generate deterministic synthetic EHR profiles for the given seed."""
    if n_patients < 1:
        raise ValueError("n_patients must be at least 1")
    rng = np.random.default_rng(seed)
    provenance = f"synthetic:ehr_generator_v1:seed={seed}"
    patients: list[SyntheticPatient] = []

    for index in range(n_patients):
        patient_id = f"{ID_PREFIX}{index + 1:04d}"
        age = int(rng.integers(35, 79))
        sex = "female" if rng.random() < 0.5 else "male"
        has_t2d = bool(rng.random() < 0.85)

        records: list[ClinicalRecord] = []
        if has_t2d:
            latent = float(np.clip(rng.normal(7.6, 1.1), 6.5, 11.0))
            diagnosis_years = int(rng.integers(1, min(20, age - 18) + 1))
            diagnosis_date = reference_date - timedelta(days=int(round(diagnosis_years * 365.25)))
            records.append(
                build_clinical_record(
                    patient_id=patient_id,
                    record_type="diagnosis",
                    recorded_at=diagnosis_date,
                    provenance=provenance,
                    value_text="Type 2 diabetes mellitus",
                )
            )
        else:
            latent = float(np.clip(rng.normal(5.2, 0.3), 4.6, 5.7))
            diagnosis_date = None

        if rng.random() < 0.9:  # HbA1c measured in the last 90 days
            measured = round(float(np.clip(latent + rng.normal(0.0, 0.1), 3.0, 20.0)), 1)
            when = reference_date - timedelta(days=int(rng.integers(0, 90))) + timedelta(hours=9)
            records.append(
                build_clinical_record(
                    patient_id=patient_id, record_type="hba1c", recorded_at=when,
                    provenance=provenance, value_num=measured, unit="%",
                )
            )
        if rng.random() < 0.6:  # fasting glucose, loosely consistent with HbA1c
            value = int(round(float(np.clip(28.7 * latent - 46.7 + rng.normal(0.0, 15.0), 70.0, 300.0))))
            when = reference_date - timedelta(days=int(rng.integers(0, 30)))
            records.append(
                build_clinical_record(
                    patient_id=patient_id, record_type="fasting_glucose", recorded_at=when,
                    provenance=provenance, value_num=float(value), unit="mg/dL",
                )
            )
        if rng.random() < 0.7:
            value = round(float(np.clip(rng.normal(88.0, 15.0), 25.0, 130.0)))
            when = reference_date - timedelta(days=int(rng.integers(0, 120)))
            records.append(
                build_clinical_record(
                    patient_id=patient_id, record_type="egfr", recorded_at=when,
                    provenance=provenance, value_num=float(value), unit="mL/min/1.73m2",
                )
            )
        if rng.random() < 0.5:
            value = int(round(float(np.clip(rng.normal(112.0, 28.0), 45.0, 220.0))))
            when = reference_date - timedelta(days=int(rng.integers(0, 180)))
            records.append(
                build_clinical_record(
                    patient_id=patient_id, record_type="ldl_cholesterol", recorded_at=when,
                    provenance=provenance, value_num=float(value), unit="mg/dL",
                )
            )
        if rng.random() < 0.85:
            value = round(float(np.clip(rng.normal(27.5, 4.0), 18.5, 42.0)), 1)
            when = reference_date - timedelta(days=int(rng.integers(0, 365)))
            records.append(
                build_clinical_record(
                    patient_id=patient_id, record_type="bmi", recorded_at=when,
                    provenance=provenance, value_num=value, unit="kg/m2",
                )
            )

        if has_t2d and diagnosis_date is not None:
            if rng.random() < 0.8:  # metformin, started after diagnosis
                records.append(
                    build_clinical_record(
                        patient_id=patient_id, record_type="medication",
                        recorded_at=diagnosis_date + timedelta(days=1),
                        provenance=provenance, value_text="metformin",
                    )
                )
            if rng.random() < 0.35:
                agent = SECOND_AGENTS[int(rng.integers(0, len(SECOND_AGENTS)))]
                records.append(
                    build_clinical_record(
                        patient_id=patient_id, record_type="medication",
                        recorded_at=reference_date - timedelta(days=60),
                        provenance=provenance, value_text=agent,
                    )
                )

        profile = PatientProfile(
            patient_id=patient_id,
            display_label=f"Synthetic patient {index + 1:02d}",
            age=age,
            sex=sex,  # type: ignore[arg-type]
            t2d_status="type2_diabetes" if has_t2d else "no_diabetes_recorded",
            synthetic_status=synthetic_status,
        )
        patients.append(SyntheticPatient(profile=profile, records=tuple(records), latent_hba1c_pct=latent))
    return patients
