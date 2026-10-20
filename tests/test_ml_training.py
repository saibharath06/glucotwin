"""Splits, baselines, training, metrics and artifact persistence."""

import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest

from glucotwin import repository
from glucotwin.db import connect
from glucotwin.ml import dataset as ds
from glucotwin.ml.artifacts import Forecaster, ModelNotAvailableError, artifact_paths
from glucotwin.ml.features import FEATURE_NAMES
from glucotwin.ml.train import TrainingConfig, TrainingError, train_and_evaluate


def windows_for(cohort):
    obs = {pid: g[["timestamp", "glucose_mg_dl"]].astype({"glucose_mg_dl": float}).reset_index(drop=True)
           for pid, g in cohort.cgm.groupby("patient_id")}
    return ds.build_window_dataset(obs)


# --- Splits ---------------------------------------------------------------------


def test_patient_split_is_disjoint_and_deterministic(trained_env):
    w = windows_for(trained_env["cohort"])
    a, b = ds.plan_split(w, seed=5), ds.plan_split(w, seed=5)
    assert a.train_patients == b.train_patients and a.test_patients == b.test_patients
    assert not set(a.train_patients) & set(a.test_patients)
    assert set(a.train_patients) | set(a.test_patients) == set(w["patient_id"])


def test_overlapping_windows_never_straddle_the_splits(trained_env):
    w = windows_for(trained_env["cohort"])
    plan = ds.plan_split(w)
    splits = ds.apply_split(w, plan)
    assert set(splits["train"]["patient_id"]).isdisjoint(splits["patient_holdout"]["patient_id"])
    for pid, split_time in plan.temporal_split_times.items():
        train = splits["train"][splits["train"]["patient_id"] == pid]
        later = splits["temporal_check"][splits["temporal_check"]["patient_id"] == pid]
        assert (train["target_time"] <= split_time).all()  # labels of training windows end before the split
        assert (later["window_start"] >= split_time).all()  # temporal-check inputs start after it
        if len(train) and len(later):
            assert train["target_time"].max() <= later["window_start"].min()


def test_split_needs_two_patients():
    w = pd.DataFrame({"patient_id": ["A-01"] * 3, "cutoff": pd.date_range("2026-01-01", periods=3, freq="5min")})
    with pytest.raises(ValueError):
        ds.plan_split(w)


# --- Baselines ------------------------------------------------------------------


def test_baselines():
    frame = pd.DataFrame({"latest_glucose": [100.0, 150.0, 390.0], "slope_60": [0.5, -0.25, 1.0]})
    np.testing.assert_allclose(ds.persistence_forecast(frame), [100, 150, 390])
    np.testing.assert_allclose(ds.linear_trend_forecast(frame), [160, 120, 400])  # clipped at 400
    assert list(ds.persistence_event_rule(frame)) == [0, 0, 1]
    assert list(ds.trend_event_rule(frame)) == [0, 0, 1]
    frame2 = pd.DataFrame({"latest_glucose": [170.0], "slope_60": [0.2]})  # 170 -> 194 crosses 180
    assert list(ds.persistence_event_rule(frame2)) == [0]
    assert list(ds.trend_event_rule(frame2)) == [1]


# --- Training and artifacts -----------------------------------------------------


def test_training_writes_artifacts_and_evaluations(trained_env):
    model_path, sidecar_path = artifact_paths(trained_env["models"])
    assert model_path.exists() and sidecar_path.exists()
    side = json.loads(sidecar_path.read_text())
    for key in ("model_version", "trained_at_utc", "feature_schema", "training_config", "dataset_description",
                "metrics", "baseline_comparisons", "regressor_split_counts", "environment"):
        assert key in side
    assert [f["name"] for f in side["feature_schema"]] == list(FEATURE_NAMES)
    conn = connect(trained_env["db"])
    try:
        rows = repository.list_model_evaluations(conn, side["model_version"])
    finally:
        conn.close()
    methods = {(r["evaluation_split"], r["task"], r["method"]) for r in rows}
    for split in ("patient_holdout", "temporal_check"):
        for method in ("model", "persistence", "linear_trend"):
            assert (split, "regression_120min", method) in methods
    assert all(r["n_samples"] > 0 and r["n_patients"] > 0 for r in rows)


def test_reported_metrics_match_a_recomputation(trained_env):
    """Stored metrics are recomputed independently from the held-out windows."""
    report = trained_env["report"]
    test = report["splits"]["patient_holdout"].dropna(subset=["target_glucose"])
    model = Forecaster.load(trained_env["models"])
    pred = np.clip(test["latest_glucose"] + model.regressor.predict(test[list(FEATURE_NAMES)].astype(float)), 20, 600)
    stored = report["sidecar"]["metrics"]["regression"]["patient_holdout"]
    assert stored["model"]["mae"] == pytest.approx(np.mean(np.abs(pred - test["target_glucose"])))
    assert stored["persistence"]["mae"] == pytest.approx(np.mean(np.abs(test["latest_glucose"] - test["target_glucose"])))
    assert stored["model"]["n_samples"] == len(test)
    cmp = report["sidecar"]["baseline_comparisons"]["model_vs_persistence"]
    assert cmp["model_better"] == (stored["model"]["mae"] < stored["persistence"]["mae"])


def test_model_was_fitted_on_training_patients_only(trained_env):
    report = trained_env["report"]
    train = report["splits"]["train"]
    assert report["n_train_rows"] == int(train["target_glucose"].notna().sum())
    assert set(train["patient_id"]) == set(report["plan"].train_patients)


def test_artifact_round_trip_gives_identical_predictions(trained_env):
    bundle = joblib.load(artifact_paths(trained_env["models"])[0])
    loaded = Forecaster.load(trained_env["models"])
    X = trained_env["report"]["splits"]["patient_holdout"][list(FEATURE_NAMES)].astype(float).head(50)
    np.testing.assert_array_equal(bundle["regressor"].predict(X), loaded.regressor.predict(X))
    feats = X.iloc[0].to_dict()
    forecast = loaded.predict(feats)
    assert forecast.predicted_glucose == pytest.approx(feats["latest_glucose"] + bundle["regressor"].predict(X.iloc[[0]])[0])
    assert forecast.horizon_min == 120


def test_shap_contributions_add_up_to_the_prediction(trained_env):
    pytest.importorskip("shap")
    loaded = Forecaster.load(trained_env["models"])
    feats = trained_env["report"]["splits"]["patient_holdout"][list(FEATURE_NAMES)].astype(float).iloc[3].to_dict()
    contribs = loaded.explain(feats, top_k=len(FEATURE_NAMES))
    assert contribs and contribs[0].method == "shap"
    forecast = loaded.predict(feats)
    total = loaded.shap_base_value() + sum(c.contribution for c in contribs)
    assert total == pytest.approx(forecast.predicted_change, abs=1e-3)


def test_explanations_fall_back_without_shap(trained_env, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_shap(name, *args, **kwargs):
        if name == "shap":
            raise ImportError("shap disabled for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_shap)
    loaded = Forecaster.load(trained_env["models"])
    feats = trained_env["report"]["splits"]["patient_holdout"][list(FEATURE_NAMES)].astype(float).iloc[0].to_dict()
    contribs = loaded.explain(feats)
    assert contribs and all(c.method == "permutation_importance" for c in contribs)
    assert loaded.shap_base_value() is None


def test_unused_features_have_zero_splits(trained_env):
    counts = trained_env["report"]["sidecar"]["regressor_split_counts"]
    assert set(counts) == set(FEATURE_NAMES)
    # Training forecasts are made at reading arrival, so this feature is constant.
    assert counts["minutes_since_last_reading"] == 0


def test_missing_or_mismatched_artifact_is_refused(tmp_path, trained_env):
    with pytest.raises(ModelNotAvailableError):
        Forecaster.load(tmp_path / "nothing_here")
    import shutil
    target = tmp_path / "models"
    shutil.copytree(trained_env["models"], target)
    sidecar = artifact_paths(target)[1]
    data = json.loads(sidecar.read_text())
    data["model_version"] = "something-else"
    sidecar.write_text(json.dumps(data))
    with pytest.raises(ModelNotAvailableError):
        Forecaster.load(target)


def test_classifier_is_skipped_when_events_are_too_few(trained_copy, tmp_path):
    cfg = TrainingConfig(min_event_positives_fit=10**9)
    report = train_and_evaluate(trained_copy["db"], tmp_path / "m", cfg, write_evaluations=False)
    status = report["sidecar"]["classifier_status"]
    assert status["trained"] is False and "need" in status["reason"]
    loaded = Forecaster.load(tmp_path / "m")
    assert loaded.classifier is None
    feats = report["splits"]["patient_holdout"][list(FEATURE_NAMES)].astype(float).iloc[0].to_dict()
    assert loaded.predict(feats).event_probability is None
    assert "model" not in report["sidecar"]["metrics"]["event"]["patient_holdout"]


def test_training_refuses_too_little_data(db_path, tmp_path):
    with pytest.raises(TrainingError):
        train_and_evaluate(db_path, tmp_path / "m")


def test_event_metrics_are_consistent(trained_env):
    for split in trained_env["report"]["sidecar"]["metrics"]["event"].values():
        for m in split.values():
            cm = m["confusion_matrix"]
            assert cm["tp"] + cm["fp"] + cm["fn"] + cm["tn"] == m["n_samples"]
            assert cm["tp"] + cm["fn"] == m["n_positive"]
            if cm["tp"] + cm["fp"]:
                assert m["precision"] == pytest.approx(cm["tp"] / (cm["tp"] + cm["fp"]))
            assert not math.isnan(m["recall"])


def test_train_script_runs(trained_copy, tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, str(root / "scripts" / "train_model.py"), "--db", str(trained_copy["db"]),
                          "--models-dir", str(tmp_path / "m")], capture_output=True, text=True, cwd=root)
    assert out.returncode == 0, out.stderr
    assert "patient_holdout" in out.stdout and "MAE" in out.stdout
    missing = subprocess.run([sys.executable, str(root / "scripts" / "train_model.py"), "--db", str(tmp_path / "none.sqlite")],
                             capture_output=True, text=True, cwd=root)
    assert missing.returncode == 1 and "build_demo_db" in missing.stderr


def test_terminal_demo_script_runs(trained_copy):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, str(root / "scripts" / "demo_twin.py"), "--db", str(trained_copy["db"]),
                          "--models-dir", str(trained_copy["models"]), "--hours", "6"],
                         capture_output=True, text=True, cwd=root)
    assert out.returncode == 0, out.stderr
    assert "SIMULATED DATA" in out.stdout and "Checked" in out.stdout and "held out from training" in out.stdout
