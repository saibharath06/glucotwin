"""Simulated integrated demo cohort: synthetic EHR plus synthetic CGM, linked by patient ID.

The two sources are generated independently. The CGM mean is derived from each
patient's latent HbA1c. This is a consistency device for the demo only, and it
does not show that the records describe the same real person.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from glucotwin.models import ClinicalRecord, PatientProfile
from glucotwin.synthetic.cgm import adag_mean_glucose_mg_dl, generate_cgm_series
from glucotwin.synthetic.ehr import REFERENCE_DATE, generate_synthetic_ehr

COHORT_ASSUMPTIONS: tuple[str, ...] = (
    "All patients, clinical records and CGM traces are fictional. Patient IDs use the "
    "GT-SYN- prefix and are not derived from any real identifier.",
    "EHR and CGM are generated independently. The CGM mean is set from each patient's "
    "latent HbA1c through the ADAG approximation (mean glucose ≈ 28.7 × HbA1c − 46.7 mg/dL). "
    "This links the two sources for demo consistency only, not as evidence that they describe one real person.",
    "The CGM traces come from a simplified model (circadian rhythm, three meal excursions "
    "per day, autoregressive noise). They do not reproduce real Type 2 diabetes physiology.",
    "Synthetic HbA1c and medication values exist as labelled synthetic records. They must "
    "never be presented as real measurements.",
)


@dataclass(frozen=True)
class DemoCohort:
    profiles: tuple[PatientProfile, ...]
    clinical_records: tuple[ClinicalRecord, ...]
    cgm: pd.DataFrame
    seed: int
    days: int
    reference_date: datetime
    assumptions: tuple[str, ...] = COHORT_ASSUMPTIONS


def build_demo_cohort(
    n_patients: int = 6,
    seed: int = 20260630,
    days: int = 14,
    reference_date: datetime = REFERENCE_DATE,
) -> DemoCohort:
    """Build a deterministic simulated cohort. The same arguments always give identical data."""
    if days < 1:
        raise ValueError("days must be at least 1")
    specs = generate_synthetic_ehr(
        n_patients, seed, reference_date=reference_date, synthetic_status="simulated_integrated_cohort"
    )
    start = reference_date - timedelta(days=days)
    profiles: list[PatientProfile] = []
    records: list[ClinicalRecord] = []
    frames: list[pd.DataFrame] = []
    for index, spec in enumerate(specs):
        rng = np.random.default_rng([seed, index, 1])
        mean = adag_mean_glucose_mg_dl(spec.latent_hba1c_pct)
        frames.append(generate_cgm_series(spec.profile.patient_id, mean, start, days, rng))
        profiles.append(spec.profile)
        records.extend(spec.records)
    return DemoCohort(
        profiles=tuple(profiles),
        clinical_records=tuple(records),
        cgm=pd.concat(frames, ignore_index=True),
        seed=seed,
        days=days,
        reference_date=reference_date,
    )
