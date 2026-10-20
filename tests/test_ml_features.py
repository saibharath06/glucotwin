"""Leakage and correctness tests for prediction-time features and window labels."""

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from glucotwin.config import FORECAST_HORIZON_MIN, MIN_READINGS_IN_WINDOW
from glucotwin.ml.dataset import build_patient_windows
from glucotwin.ml.features import FEATURE_NAMES, compute_features

T0 = datetime(2026, 6, 1, 8, 0, 0)


def series(n: int, start: datetime = T0, step_min: int = 5, values=None) -> pd.DataFrame:
    ts = [start + timedelta(minutes=step_min * i) for i in range(n)]
    vals = values if values is not None else [100.0 + i for i in range(n)]
    return pd.DataFrame({"timestamp": pd.to_datetime(ts), "glucose_mg_dl": np.asarray(vals, dtype=float)})


def same(a: dict, b: dict) -> bool:
    return all((math.isnan(a[k]) and math.isnan(b[k])) or a[k] == b[k] for k in FEATURE_NAMES)


def test_features_ignore_everything_after_the_cutoff():
    obs = series(60)
    cutoff = obs["timestamp"].iloc[30].to_pydatetime()
    full, _ = compute_features(obs, cutoff)
    truncated, _ = compute_features(obs.iloc[:31], cutoff)
    future_changed = obs.copy()
    future_changed.loc[31:, "glucose_mg_dl"] = 999.0  # wildly different future
    perturbed, _ = compute_features(future_changed, cutoff)
    assert same(full, truncated)
    assert same(full, perturbed)


def test_window_features_never_change_when_future_values_change(small_cohort):
    """Every window of a real synthetic patient: features are identical when all
    values after its cutoff are replaced. This is the core no-leakage guarantee."""
    pid = small_cohort.profiles[0].patient_id
    obs = small_cohort.cgm[small_cohort.cgm["patient_id"] == pid][["timestamp", "glucose_mg_dl"]].astype({"glucose_mg_dl": float})
    obs = obs.reset_index(drop=True)
    windows = build_patient_windows(pid, obs)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(windows), size=25, replace=False):
        cutoff = windows["cutoff"].iloc[i]
        scrambled = obs.copy()
        after = scrambled["timestamp"] > cutoff
        scrambled.loc[after, "glucose_mg_dl"] = rng.uniform(40, 400, after.sum())
        recomputed, _ = compute_features(scrambled, cutoff.to_pydatetime())
        assert same(windows.iloc[i][list(FEATURE_NAMES)].to_dict(), recomputed)


def test_labels_come_only_from_the_future():
    obs = series(80)
    windows = build_patient_windows("GT-T-001", obs)
    row = windows.iloc[0]
    target_time = row["cutoff"] + timedelta(minutes=FORECAST_HORIZON_MIN)
    expected = obs.loc[obs["timestamp"] == target_time, "glucose_mg_dl"].iloc[0]
    assert row["target_glucose"] == expected
    assert row["target_glucose"] != row["latest_glucose"]
    assert row["window_start"] == row["cutoff"] - timedelta(minutes=60)


def test_basic_feature_values():
    obs = series(13)  # 100..112 at 5-minute steps: slope 0.2 mg/dL/min
    feats, n = compute_features(obs, obs["timestamp"].iloc[-1].to_pydatetime())
    assert n == 13
    assert feats["latest_glucose"] == 112
    assert feats["glucose_lag_60"] == 100
    assert feats["slope_60"] == pytest.approx(0.2)
    assert feats["slope_15"] == pytest.approx(0.2)
    assert feats["mean_60"] == pytest.approx(106)
    assert feats["min_60"] == 100 and feats["max_60"] == 112
    assert feats["max_gap_60"] == 5
    assert feats["minutes_since_last_reading"] == 0


def test_missing_lag_is_nan_not_imputed():
    obs = series(13).drop(index=[9]).reset_index(drop=True)  # remove the reading 15 min before the cutoff
    feats, n = compute_features(obs, obs["timestamp"].iloc[-1].to_pydatetime())
    assert n == 12
    assert math.isnan(feats["glucose_lag_15"])
    assert math.isnan(feats["slope_15"])
    assert feats["max_gap_60"] == 10


def test_sparse_windows_are_skipped():
    obs = series(40, step_min=10)  # only 7 readings per 60-minute window
    assert MIN_READINGS_IN_WINDOW > 7
    assert build_patient_windows("GT-T-001", obs).empty


def test_target_missing_when_no_reading_at_horizon():
    obs = series(40)  # 195 minutes: only windows with a cutoff in the first 75 minutes have a 120-min target
    windows = build_patient_windows("GT-T-001", obs)
    assert windows["target_glucose"].notna().any()
    assert windows["target_glucose"].isna().any()


def test_prediction_time_before_cutoff_is_refused():
    obs = series(13)
    cutoff = obs["timestamp"].iloc[-1].to_pydatetime()
    with pytest.raises(ValueError):
        compute_features(obs, cutoff, as_of=cutoff - timedelta(minutes=1))
    feats, _ = compute_features(obs, cutoff, as_of=cutoff + timedelta(minutes=20))
    assert feats["minutes_since_last_reading"] == 20


def test_no_reading_before_cutoff_raises():
    obs = series(5)
    with pytest.raises(ValueError):
        compute_features(obs, T0 - timedelta(minutes=1))
