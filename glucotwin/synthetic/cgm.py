"""Synthetic CGM generator and fault injector.

The generator is a deliberately simple illustrative model: a circadian rhythm,
three meal excursions per day, and autoregressive sensor-like noise. It does not
reproduce real Type 2 diabetes physiology. The series is calibrated so its
empirical mean equals the requested target, and it is clipped to a plausible
CGM range and rounded to whole mg/dL, as most CGMs report.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from glucotwin.timeutils import DB_TS_FORMAT

CGM_INTERVAL_MIN = 5
CANONICAL_CGM_COLUMNS: tuple[str, ...] = ("patient_id", "timestamp", "glucose_mg_dl", "unit")

ADAG_SLOPE = 28.7  # ADAG regression: estimated mean glucose = 28.7 * HbA1c - 46.7 (mg/dL)
ADAG_INTERCEPT = -46.7
CIRCADIAN_AMPLITUDE = 6.0
CIRCADIAN_PEAK_H = 17.0
MEAL_TIMES_H: tuple[float, ...] = (7.5, 12.5, 19.0)
MEAL_AMPLITUDE_MEAN: tuple[float, ...] = (40.0, 45.0, 55.0)
MEAL_PEAK_MIN = 50.0
MEAL_DURATION_MIN = 240.0
NOISE_PHI = 0.95
NOISE_SIGMA = 2.0
CLIP_MIN_MG_DL = 40.0
CLIP_MAX_MG_DL = 400.0


def adag_mean_glucose_mg_dl(hba1c_pct: float) -> float:
    """Approximate mean glucose implied by HbA1c (ADAG regression, Nathan et al., 2008)."""
    return ADAG_SLOPE * hba1c_pct + ADAG_INTERCEPT


def generate_cgm_series(
    patient_id: str,
    mean_mg_dl: float,
    start_date: datetime,
    days: int,
    rng: np.random.Generator,
    interval_min: int = CGM_INTERVAL_MIN,
) -> pd.DataFrame:
    """Generate one patient's CGM trace starting at local midnight of start_date."""
    if days < 1:
        raise ValueError("days must be at least 1")
    start = pd.Timestamp(start_date).normalize()
    steps = days * (24 * 60 // interval_min)
    t_min = np.arange(steps) * interval_min
    time_of_day_h = (t_min / 60.0) % 24.0

    circadian = CIRCADIAN_AMPLITUDE * np.cos(2 * np.pi * (time_of_day_h - CIRCADIAN_PEAK_H) / 24.0)

    meal = np.zeros(steps)
    for day in range(days):
        for meal_hour, amplitude_mean in zip(MEAL_TIMES_H, MEAL_AMPLITUDE_MEAN):
            meal_time = day * 1440 + (meal_hour + rng.normal(0.0, 0.4)) * 60.0
            amplitude = max(10.0, rng.normal(amplitude_mean, 12.0))
            delta = t_min - meal_time
            mask = (delta >= 0) & (delta <= MEAL_DURATION_MIN)
            x = delta[mask] / MEAL_PEAK_MIN
            meal[mask] += amplitude * x * np.exp(1.0 - x)

    shocks = rng.normal(0.0, NOISE_SIGMA, steps)
    noise = np.empty(steps)
    noise[0] = shocks[0]
    for i in range(1, steps):
        noise[i] = NOISE_PHI * noise[i - 1] + shocks[i]

    raw = circadian + meal + noise
    raw = raw - raw.mean() + mean_mg_dl
    values = np.clip(np.round(raw), CLIP_MIN_MG_DL, CLIP_MAX_MG_DL).astype(int)

    return pd.DataFrame(
        {
            "patient_id": patient_id,
            "timestamp": start + pd.to_timedelta(t_min, unit="min"),
            "glucose_mg_dl": values,
            "unit": "mg/dL",
        }
    )


def write_cgm_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a canonical CGM CSV (patient_id,timestamp,glucose_mg_dl,unit)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.loc[:, list(CANONICAL_CGM_COLUMNS)].to_csv(target, index=False, date_format=DB_TS_FORMAT)
    return target


def apply_sensor_faults(
    frame: pd.DataFrame,
    rng: np.random.Generator,
    *,
    gap_blocks: int = 3,
    gap_length_range: tuple[int, int] = (6, 36),
    missing_frac: float = 0.01,
    invalid_frac: float = 0.002,
    non_numeric_frac: float = 0.001,
    duplicate_frac: float = 0.005,
    swap_frac: float = 0.003,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Inject realistic export faults into a clean CGM frame, returning all-text rows.

    Returns the faulted frame and ground-truth counts. The counts let tests check
    that the validator reports exactly the faults that were injected.
    """
    work = frame.loc[:, list(CANONICAL_CGM_COLUMNS)].sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.strftime(DB_TS_FORMAT)
    work = work.astype(str)
    rows_in = len(work)

    drop = np.zeros(rows_in, dtype=bool)
    for _ in range(gap_blocks):
        length = int(rng.integers(gap_length_range[0], gap_length_range[1] + 1))
        start = int(rng.integers(0, max(rows_in - length, 1)))
        drop[start:start + length] = True
    kept = work.loc[~drop].reset_index(drop=True)
    gap_rows_removed = int(drop.sum())

    n = len(kept)
    pool = rng.permutation(n)
    k_missing = int(round(missing_frac * n))
    k_invalid = int(round(invalid_frac * n))
    k_non_numeric = int(round(non_numeric_frac * n))
    missing_idx = pool[:k_missing]
    invalid_idx = pool[k_missing:k_missing + k_invalid]
    non_numeric_idx = pool[k_missing + k_invalid:k_missing + k_invalid + k_non_numeric]
    clean_idx = pool[k_missing + k_invalid + k_non_numeric:]

    kept["glucose_mg_dl"] = kept["glucose_mg_dl"].astype(str)
    kept.loc[missing_idx, "glucose_mg_dl"] = ""
    kept.loc[invalid_idx, "glucose_mg_dl"] = "999"
    kept.loc[non_numeric_idx, "glucose_mg_dl"] = "ERR"

    k_dup = int(round(duplicate_frac * n))
    dup_source = rng.choice(clean_idx, size=min(k_dup, len(clean_idx)), replace=False)
    kept = pd.concat([kept, kept.loc[dup_source]], ignore_index=True)
    duplicates_appended = len(dup_source)

    faulted = set(int(i) for i in np.concatenate([missing_idx, invalid_idx, non_numeric_idx]))
    candidates = [
        int(p) for p in clean_idx
        if p + 1 < n and int(p) not in faulted and int(p + 1) not in faulted
        and kept.at[int(p), "patient_id"] == kept.at[int(p) + 1, "patient_id"]
    ]
    rng.shuffle(candidates)
    used: set[int] = set()
    chosen: list[int] = []
    for p in candidates:
        if len(chosen) >= int(round(swap_frac * n)):
            break
        if p in used or p + 1 in used:
            continue
        chosen.append(p)
        used.update({p, p + 1})
    order = np.arange(len(kept))
    for p in chosen:
        order[p], order[p + 1] = order[p + 1], order[p]
    kept = kept.iloc[order].reset_index(drop=True)

    truth = {
        "rows_in_clean_export": rows_in,
        "gap_rows_removed": gap_rows_removed,
        "missing_glucose": k_missing,
        "out_of_range": k_invalid,
        "non_numeric_glucose": k_non_numeric,
        "duplicates_appended": duplicates_appended,
        "adjacent_swaps": len(chosen),
        "expected_accepted": n - k_missing - k_invalid - k_non_numeric,
        "expected_rows_received": len(kept),
    }
    return kept, truth
