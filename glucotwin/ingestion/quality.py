"""Per-patient data-quality metrics for accepted CGM observations.

Gaps are reported, never imputed. Coverage is approximate: it compares the number
of accepted readings with the number of grid slots spanned at the configured interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from glucotwin.config import CGM_SAMPLE_INTERVAL_MIN, GAP_FACTOR


@dataclass(frozen=True)
class GapSegment:
    start: datetime
    end: datetime
    minutes: float


@dataclass(frozen=True)
class PatientQuality:
    patient_id: str
    observations: int
    first_timestamp: datetime
    last_timestamp: datetime
    expected_samples: int
    coverage_pct: float
    median_interval_min: float | None
    gaps: tuple[GapSegment, ...]

    @property
    def missing_samples(self) -> int:
        return max(self.expected_samples - self.observations, 0)

    @property
    def longest_gap_min(self) -> float:
        return max((g.minutes for g in self.gaps), default=0.0)


def compute_quality(
    accepted: pd.DataFrame,
    interval_min: int = CGM_SAMPLE_INTERVAL_MIN,
    gap_factor: float = GAP_FACTOR,
) -> list[PatientQuality]:
    """Compute quality metrics for each patient in an accepted-observations frame."""
    results: list[PatientQuality] = []
    if accepted.empty:
        return results
    step = pd.Timedelta(minutes=interval_min)
    threshold = step * gap_factor
    for patient_id, group in accepted.sort_values("timestamp").groupby("patient_id", sort=True):
        ts = pd.to_datetime(group["timestamp"]).reset_index(drop=True)
        observations = len(ts)
        span = ts.iloc[-1] - ts.iloc[0]
        expected = int(span // step) + 1
        coverage = min(observations / expected, 1.0) * 100.0 if expected > 0 else 100.0
        deltas = ts.diff().dropna()
        median = float(deltas.median().total_seconds() / 60.0) if len(deltas) else None
        gaps = tuple(
            GapSegment(
                start=ts[i - 1].to_pydatetime(),
                end=ts[i].to_pydatetime(),
                minutes=float((ts[i] - ts[i - 1]).total_seconds() / 60.0),
            )
            for i in deltas[deltas > threshold].index
        )
        results.append(
            PatientQuality(
                patient_id=str(patient_id),
                observations=observations,
                first_timestamp=ts.iloc[0].to_pydatetime(),
                last_timestamp=ts.iloc[-1].to_pydatetime(),
                expected_samples=expected,
                coverage_pct=round(coverage, 2),
                median_interval_min=median,
                gaps=gaps,
            )
        )
    return results
