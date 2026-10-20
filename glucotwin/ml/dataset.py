"""Supervised windows, labels and leakage-safe splits.

One sample per accepted reading (the cutoff). Features use only readings in
[cutoff - 60 min, cutoff]; labels use only readings in (cutoff, cutoff + 120 min].

Split policy
------------
1. Patient holdout (primary): patients are assigned wholly to train or test, so
   overlapping windows of one patient never straddle the split.
2. Temporal check (secondary): inside each training patient's timeline a split
   time divides the data at 80 %. The model is fitted only on windows whose label
   horizon ends at or before the split time; temporal-check windows start (their
   input window begins) at or after it. Windows straddling the split are purged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from glucotwin.config import (
    CGM_SAMPLE_INTERVAL_MIN,
    EVENT_THRESHOLD_MG_DL,
    FORECAST_HORIZON_MIN,
    INPUT_WINDOW_MIN,
    MIN_FUTURE_COVERAGE,
    MIN_READINGS_IN_WINDOW,
    TARGET_TOLERANCE_MIN,
)
from glucotwin.ml.features import FEATURE_NAMES, _value_near, features_at_index, to_minutes

META_COLUMNS: tuple[str, ...] = (
    "patient_id", "cutoff", "window_start", "target_time",
    "target_glucose", "event_label", "future_readings",
)
FUTURE_SLOTS: int = FORECAST_HORIZON_MIN // CGM_SAMPLE_INTERVAL_MIN


def build_patient_windows(
    patient_id: str,
    observations: pd.DataFrame,
    *,
    event_threshold: float = EVENT_THRESHOLD_MG_DL,
    min_readings: int = MIN_READINGS_IN_WINDOW,
) -> pd.DataFrame:
    """All supervised windows for one patient (rows without a target are kept, target NaN)."""
    frame = observations.sort_values("timestamp").reset_index(drop=True)
    columns = [*META_COLUMNS, *FEATURE_NAMES]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    t_min = to_minutes(frame["timestamp"])
    values = frame["glucose_mg_dl"].to_numpy(dtype=float)
    stamps = pd.to_datetime(frame["timestamp"]).to_numpy()

    rows: list[dict] = []
    for i in range(len(t_min)):
        cutoff = t_min[i]
        lo = int(np.searchsorted(t_min, cutoff - INPUT_WINDOW_MIN, side="left"))
        if i - lo + 1 < min_readings:
            continue
        feats = features_at_index(t_min, values, i)

        # Labels: strictly after the cutoff, never used by the features above.
        future_lo = i + 1
        future_hi = int(np.searchsorted(t_min, cutoff + FORECAST_HORIZON_MIN, side="right"))
        future_vals = values[future_lo:future_hi]
        target = _value_near(t_min[future_lo:], values[future_lo:], cutoff + FORECAST_HORIZON_MIN, TARGET_TOLERANCE_MIN)
        coverage = len(future_vals) / FUTURE_SLOTS
        if coverage >= MIN_FUTURE_COVERAGE:
            event = float(np.any(future_vals > event_threshold))
        else:
            event = np.nan
        cutoff_ts = pd.Timestamp(stamps[i])
        rows.append(
            {
                "patient_id": patient_id,
                "cutoff": cutoff_ts,
                "window_start": cutoff_ts - pd.Timedelta(minutes=INPUT_WINDOW_MIN),
                "target_time": cutoff_ts + pd.Timedelta(minutes=FORECAST_HORIZON_MIN),
                "target_glucose": target,
                "event_label": event,
                "future_readings": len(future_vals),
                **feats,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_window_dataset(observations_by_patient: Mapping[str, pd.DataFrame], **kwargs) -> pd.DataFrame:
    frames = [
        build_patient_windows(pid, obs, **kwargs)
        for pid, obs in sorted(observations_by_patient.items())
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=[*META_COLUMNS, *FEATURE_NAMES])
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class SplitPlan:
    train_patients: tuple[str, ...]
    test_patients: tuple[str, ...]
    temporal_split_times: dict[str, pd.Timestamp]
    seed: int
    test_fraction: float
    temporal_fraction: float


def plan_split(
    windows: pd.DataFrame,
    *,
    test_fraction: float = 0.3,
    temporal_fraction: float = 0.8,
    seed: int = 20260630,
) -> SplitPlan:
    """Deterministically assign patients to train/test and set per-patient temporal split times."""
    patients = sorted(str(p) for p in windows["patient_id"].unique())
    if len(patients) < 2:
        raise ValueError("a patient-grouped holdout needs at least 2 patients with usable windows")
    rng = np.random.default_rng(seed)
    order = [str(p) for p in rng.permutation(patients)]
    n_test = min(max(1, int(round(len(patients) * test_fraction))), len(patients) - 1)
    test = tuple(sorted(order[:n_test]))
    train = tuple(sorted(order[n_test:]))
    split_times: dict[str, pd.Timestamp] = {}
    for pid in train:
        cutoffs = windows.loc[windows["patient_id"] == pid, "cutoff"]
        first, last = cutoffs.min(), cutoffs.max()
        split_times[pid] = first + (last - first) * temporal_fraction
    return SplitPlan(train, test, split_times, seed, test_fraction, temporal_fraction)


def apply_split(windows: pd.DataFrame, plan: SplitPlan) -> dict[str, pd.DataFrame]:
    """Return {'train', 'temporal_check', 'patient_holdout'} frames (no overlaps)."""
    test = windows[windows["patient_id"].isin(plan.test_patients)]
    train_parts, temporal_parts = [], []
    for pid in plan.train_patients:
        own = windows[windows["patient_id"] == pid]
        split = plan.temporal_split_times[pid]
        train_parts.append(own[own["target_time"] <= split])
        temporal_parts.append(own[own["window_start"] >= split])
    empty = windows.iloc[0:0]
    return {
        "train": pd.concat(train_parts) if train_parts else empty,
        "temporal_check": pd.concat(temporal_parts) if temporal_parts else empty,
        "patient_holdout": test,
    }


# --- Baselines --------------------------------------------------------------------


def persistence_forecast(frame: pd.DataFrame) -> np.ndarray:
    """Future value equals the latest reading."""
    return frame["latest_glucose"].to_numpy(dtype=float)


def linear_trend_forecast(frame: pd.DataFrame, clip: tuple[float, float] = (40.0, 400.0)) -> np.ndarray:
    """Extrapolate the 60-minute least-squares slope over the horizon, clipped to the CGM range."""
    slope = frame["slope_60"].fillna(0.0).to_numpy(dtype=float)
    out = frame["latest_glucose"].to_numpy(dtype=float) + slope * FORECAST_HORIZON_MIN
    return np.clip(out, *clip)


def persistence_event_rule(frame: pd.DataFrame, threshold: float = EVENT_THRESHOLD_MG_DL) -> np.ndarray:
    """Event predicted if the flat (persistence) path is above the threshold."""
    return (frame["latest_glucose"].to_numpy(dtype=float) > threshold).astype(int)


def trend_event_rule(frame: pd.DataFrame, threshold: float = EVENT_THRESHOLD_MG_DL) -> np.ndarray:
    """Event predicted if the linear-trend path is above the threshold at any point in the horizon."""
    latest = frame["latest_glucose"].to_numpy(dtype=float)
    end = linear_trend_forecast(frame)
    return (np.maximum(latest, end) > threshold).astype(int)
