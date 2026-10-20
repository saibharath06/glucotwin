"""Prediction-time features for the 120-minute glucose forecasting task.

Every feature is computed only from readings with a timestamp at or before the
cutoff (the newest reading available when the forecast is made) and no earlier
than cutoff - INPUT_WINDOW_MIN. Nothing after the cutoff is ever read: the
functions slice the input arrays at the cutoff before computing anything, so a
caller cannot leak future values even by passing the whole series.

Missing readings are never imputed. A lag value with no reading near its slot
is NaN, and HistGradientBoosting handles NaN natively.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from glucotwin.config import (
    CGM_SAMPLE_INTERVAL_MIN,
    INPUT_WINDOW_MIN,
    TARGET_TOLERANCE_MIN,
)

LAG_MINUTES: tuple[int, ...] = (5, 10, 15, 30, 45, 60)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec("latest_glucose", "mg/dL", "Newest reading at or before the cutoff"),
    *(
        FeatureSpec(f"glucose_lag_{k}", "mg/dL", f"Reading {k} min before the cutoff (±{TARGET_TOLERANCE_MIN} min); NaN if absent")
        for k in LAG_MINUTES
    ),
    FeatureSpec("slope_60", "mg/dL/min", "Least-squares slope over the 60-minute window"),
    FeatureSpec("slope_15", "mg/dL/min", "(latest − reading 15 min earlier) / 15; NaN if that reading is absent"),
    FeatureSpec("mean_60", "mg/dL", "Mean of readings in the window"),
    FeatureSpec("std_60", "mg/dL", "Standard deviation (ddof=0) of readings in the window"),
    FeatureSpec("min_60", "mg/dL", "Minimum reading in the window"),
    FeatureSpec("max_60", "mg/dL", "Maximum reading in the window"),
    FeatureSpec("n_readings_60", "count", "Number of readings in the window (13 possible at 5-min sampling)"),
    FeatureSpec("max_gap_60", "min", "Longest interval between consecutive readings in the window"),
    FeatureSpec(
        "minutes_since_last_reading", "min",
        "Prediction time minus the newest reading. Forecasts are made when a reading arrives, so this is 0 "
        "in training and in the twin; it is kept for transparency and is not informative to the model.",
    ),
    FeatureSpec("tod_sin", "unitless", "sin(2π · hour-of-day / 24) of the cutoff"),
    FeatureSpec("tod_cos", "unitless", "cos(2π · hour-of-day / 24) of the cutoff"),
)
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
WINDOW_SLOTS: int = INPUT_WINDOW_MIN // CGM_SAMPLE_INTERVAL_MIN + 1


def to_minutes(timestamps: pd.Series | pd.DatetimeIndex | np.ndarray) -> np.ndarray:
    """Convert datetimes to float minutes since the Unix epoch."""
    values = pd.to_datetime(pd.Series(timestamps)).to_numpy(dtype="datetime64[s]")
    return values.astype(np.int64).astype(float) / 60.0


def _value_near(t_min: np.ndarray, values: np.ndarray, target: float, tol: float) -> float:
    """Value of the reading closest to `target` within ±tol minutes, else NaN."""
    i = int(np.searchsorted(t_min, target))
    best = np.nan
    best_dist = tol + 1e-9
    for j in (i - 1, i):
        if 0 <= j < len(t_min):
            dist = abs(t_min[j] - target)
            if dist <= best_dist:
                best, best_dist = float(values[j]), dist
    return best


def features_at_index(
    t_min: np.ndarray,
    values: np.ndarray,
    cutoff_idx: int,
    *,
    as_of_min: float | None = None,
) -> dict[str, float]:
    """Features for the window ending at reading `cutoff_idx` of a sorted series.

    The arrays are truncated to [0, cutoff_idx] before anything is computed.
    """
    t_past = t_min[: cutoff_idx + 1]
    v_past = values[: cutoff_idx + 1]
    cutoff = float(t_past[-1])
    start = int(np.searchsorted(t_past, cutoff - INPUT_WINDOW_MIN, side="left"))
    tw = t_past[start:]
    vw = v_past[start:].astype(float)

    latest = float(vw[-1])
    feats: dict[str, float] = {"latest_glucose": latest}
    for k in LAG_MINUTES:
        feats[f"glucose_lag_{k}"] = _value_near(tw, vw, cutoff - k, TARGET_TOLERANCE_MIN)

    if len(vw) >= 2 and np.ptp(tw) > 0:
        x = tw - tw.mean()
        feats["slope_60"] = float(np.dot(x, vw - vw.mean()) / np.dot(x, x))
    else:
        feats["slope_60"] = np.nan
    lag15 = feats["glucose_lag_15"]
    feats["slope_15"] = (latest - lag15) / 15.0 if not np.isnan(lag15) else np.nan
    feats["mean_60"] = float(vw.mean())
    feats["std_60"] = float(vw.std())
    feats["min_60"] = float(vw.min())
    feats["max_60"] = float(vw.max())
    feats["n_readings_60"] = float(len(vw))
    feats["max_gap_60"] = float(np.diff(tw).max()) if len(tw) >= 2 else np.nan
    as_of = cutoff if as_of_min is None else float(as_of_min)
    if as_of < cutoff:
        raise ValueError("prediction time cannot be earlier than the newest reading used")
    feats["minutes_since_last_reading"] = as_of - cutoff
    hour = (cutoff % 1440.0) / 60.0
    feats["tod_sin"] = float(np.sin(2 * np.pi * hour / 24.0))
    feats["tod_cos"] = float(np.cos(2 * np.pi * hour / 24.0))
    return {name: feats[name] for name in FEATURE_NAMES}


def compute_features(
    observations: pd.DataFrame,
    cutoff: datetime,
    *,
    as_of: datetime | None = None,
) -> tuple[dict[str, float], int]:
    """Features at `cutoff` from an observations frame (timestamp, glucose_mg_dl).

    Rows after the cutoff are dropped first. Returns (features, n_readings_in_window).
    Raises ValueError if there is no reading at or before the cutoff.
    """
    frame = observations.loc[pd.to_datetime(observations["timestamp"]) <= pd.Timestamp(cutoff)]
    frame = frame.sort_values("timestamp")
    if frame.empty:
        raise ValueError("no readings at or before the cutoff")
    t_min = to_minutes(frame["timestamp"])
    values = frame["glucose_mg_dl"].to_numpy(dtype=float)
    as_of_min = float(to_minutes(pd.Series([as_of]))[0]) if as_of is not None else None
    feats = features_at_index(t_min, values, len(t_min) - 1, as_of_min=as_of_min)
    return feats, int(feats["n_readings_60"])


def window_frame(observations: pd.DataFrame, cutoff: datetime) -> pd.DataFrame:
    """The readings a forecast at `cutoff` may use: (cutoff - window, cutoff]."""
    ts = pd.to_datetime(observations["timestamp"])
    lo = pd.Timestamp(cutoff) - pd.Timedelta(minutes=INPUT_WINDOW_MIN)
    return observations.loc[(ts >= lo) & (ts <= pd.Timestamp(cutoff))].sort_values("timestamp")
