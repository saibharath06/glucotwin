"""Train and evaluate the 120-minute forecaster from the database.

Only metrics that are actually computed are reported, each with its sample size.
Whether the model beats each baseline is computed, not assumed.
"""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance

from glucotwin import __version__, repository
from glucotwin.config import (
    EVENT_THRESHOLD_MG_DL,
    FORECAST_HORIZON_MIN,
    INPUT_WINDOW_MIN,
    MIN_FUTURE_COVERAGE,
    MIN_READINGS_IN_WINDOW,
    MODELS_DIR,
    TARGET_TOLERANCE_MIN,
)
from glucotwin.db import connect
from glucotwin.errors import GlucoTwinError
from glucotwin.ml import dataset as ds
from glucotwin.ml.artifacts import save_artifact, split_counts
from glucotwin.ml.features import FEATURE_NAMES, FEATURE_SPECS
from glucotwin.ml.metrics import classification_metrics, regression_metrics
from glucotwin.timeutils import utc_now_naive


class TrainingError(GlucoTwinError):
    """Training cannot proceed with the available data."""


def _default_hgb_params() -> dict[str, Any]:
    return {
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 40,
        "l2_regularization": 1.0,
        # Early stopping would carve a random validation set out of overlapping
        # windows of the same patients, which leaks; a fixed iteration count is used.
        "early_stopping": False,
    }


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 20260630
    test_fraction: float = 0.3
    temporal_fraction: float = 0.8
    calibration_fraction: float = 0.34
    hgb_params: dict[str, Any] = field(default_factory=_default_hgb_params)
    min_train_windows: int = 200
    min_event_positives_fit: int = 50
    min_event_class_eval: int = 20
    event_decision_threshold: float = 0.5
    permutation_repeats: int = 5
    permutation_max_rows: int = 4000


def load_observations(db_path: str | Path) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]], list[dict[str, Any]]]:
    conn = connect(db_path)
    try:
        patients = repository.list_patients(conn)
        obs = {p["patient_id"]: repository.get_observations(conn, p["patient_id"]) for p in patients}
        imports = repository.list_dataset_imports(conn)
        for p in patients:
            p["provenance"] = repository.get_patient_provenance(conn, p["patient_id"])
    finally:
        conn.close()
    return {k: v for k, v in obs.items() if not v.empty}, patients, imports


def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    sub = frame[frame["target_glucose"].notna()]
    X = sub[list(FEATURE_NAMES)].astype(float)
    y = (sub["target_glucose"] - sub["latest_glucose"]).to_numpy(dtype=float)
    return X, y


def _evaluate_regression(model: HistGradientBoostingRegressor, frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    sub = frame[frame["target_glucose"].notna()]
    if sub.empty:
        return {}
    y_true = sub["target_glucose"].to_numpy(dtype=float)
    pids = sub["patient_id"].to_numpy()
    X = sub[list(FEATURE_NAMES)].astype(float)
    model_pred = np.clip(sub["latest_glucose"].to_numpy() + model.predict(X), 20.0, 600.0)
    return {
        "model": regression_metrics(y_true, model_pred, pids),
        "persistence": regression_metrics(y_true, ds.persistence_forecast(sub), pids),
        "linear_trend": regression_metrics(y_true, ds.linear_trend_forecast(sub), pids),
    }


def _evaluate_event(classifier: Any | None, frame: pd.DataFrame, threshold: float) -> dict[str, dict[str, Any]]:
    sub = frame[frame["event_label"].notna()]
    if sub.empty:
        return {}
    y = sub["event_label"].to_numpy(dtype=int)
    pids = sub["patient_id"].to_numpy()
    out = {
        "persistence_rule": classification_metrics(y, ds.persistence_event_rule(sub), None, pids),
        "trend_rule": classification_metrics(y, ds.trend_event_rule(sub), None, pids),
    }
    if classifier is not None:
        score = classifier.predict_proba(sub[list(FEATURE_NAMES)].astype(float))[:, 1]
        out["model"] = classification_metrics(y, (score >= threshold).astype(int), score, pids)
    return out


def _fit_event_classifier(
    train: pd.DataFrame, plan: ds.SplitPlan, config: TrainingConfig, eval_frames: dict[str, pd.DataFrame]
) -> tuple[Any | None, dict[str, Any]]:
    """Fit + calibrate the event classifier only if there is enough data to evaluate it."""
    status: dict[str, Any] = {"trained": False}
    patients = list(plan.train_patients)
    if len(patients) < 2:
        status["reason"] = "fewer than 2 training patients: cannot hold out a calibration group"
        return None, status
    rng = np.random.default_rng(config.seed + 1)
    order = [str(p) for p in rng.permutation(patients)]
    n_cal = min(max(1, int(round(len(order) * config.calibration_fraction))), len(order) - 1)
    cal_patients, fit_patients = sorted(order[:n_cal]), sorted(order[n_cal:])
    labelled = train[train["event_label"].notna()]
    fit = labelled[labelled["patient_id"].isin(fit_patients)]
    cal = labelled[labelled["patient_id"].isin(cal_patients)]
    status.update({"fit_patients": fit_patients, "calibration_patients": cal_patients})

    def counts(frame: pd.DataFrame) -> tuple[int, int]:
        pos = int(frame["event_label"].sum())
        return pos, int(len(frame) - pos)

    fit_pos, fit_neg = counts(fit)
    cal_pos, cal_neg = counts(cal)
    status["class_counts"] = {"fit": [fit_neg, fit_pos], "calibration": [cal_neg, cal_pos]}
    reasons = []
    if fit_pos < config.min_event_positives_fit or fit_neg < config.min_event_positives_fit:
        reasons.append(f"fit set has {fit_pos} positive / {fit_neg} negative windows (need ≥{config.min_event_positives_fit} each)")
    if min(cal_pos, cal_neg) < config.min_event_class_eval:
        reasons.append(f"calibration set has {cal_pos} positive / {cal_neg} negative windows (need ≥{config.min_event_class_eval} each)")
    test = eval_frames["patient_holdout"]
    test = test[test["event_label"].notna()]
    test_pos, test_neg = counts(test)
    status["class_counts"]["patient_holdout"] = [test_neg, test_pos]
    if min(test_pos, test_neg) < config.min_event_class_eval:
        reasons.append(f"held-out set has {test_pos} positive / {test_neg} negative windows (need ≥{config.min_event_class_eval} each)")
    if reasons:
        status["reason"] = "; ".join(reasons)
        return None, status

    base = HistGradientBoostingClassifier(random_state=config.seed, **config.hgb_params)
    base.fit(fit[list(FEATURE_NAMES)].astype(float), fit["event_label"].astype(int))
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    calibrated.fit(cal[list(FEATURE_NAMES)].astype(float), cal["event_label"].astype(int))
    status.update({"trained": True, "calibration_method": "sigmoid (Platt) on held-out training patients"})
    return calibrated, status


def train_and_evaluate(
    db_path: str | Path,
    models_dir: str | Path = MODELS_DIR,
    config: TrainingConfig | None = None,
    *,
    now: datetime | None = None,
    write_evaluations: bool = True,
) -> dict[str, Any]:
    cfg = config or TrainingConfig()
    trained_at = now or utc_now_naive()
    model_version = "hgb-" + trained_at.strftime("%Y%m%dT%H%M%SZ")

    observations, patients, imports = load_observations(db_path)
    if len(observations) < 2:
        raise TrainingError(
            f"found {len(observations)} patient(s) with CGM data; at least 2 are needed. "
            "Build the demo database first: python scripts/build_demo_db.py"
        )
    windows = ds.build_window_dataset(observations)
    if windows.empty:
        raise TrainingError("no usable 60-minute windows were found in the stored observations")
    plan = ds.plan_split(windows, test_fraction=cfg.test_fraction, temporal_fraction=cfg.temporal_fraction, seed=cfg.seed)
    splits = ds.apply_split(windows, plan)
    overlap = set(splits["train"]["patient_id"]) & set(splits["patient_holdout"]["patient_id"])
    if overlap:  # defensive: the split must be patient-disjoint
        raise TrainingError(f"patient leakage between train and test: {sorted(overlap)}")

    X_train, y_train = _xy(splits["train"])
    if len(X_train) < cfg.min_train_windows:
        raise TrainingError(f"only {len(X_train)} training windows with a target; need {cfg.min_train_windows}")

    regressor = HistGradientBoostingRegressor(random_state=cfg.seed, **cfg.hgb_params)
    regressor.fit(X_train, y_train)

    regression_results = {
        split: _evaluate_regression(regressor, splits[split]) for split in ("patient_holdout", "temporal_check")
    }
    classifier, classifier_status = _fit_event_classifier(splits["train"], plan, cfg, splits)
    event_results = {
        split: _evaluate_event(classifier, splits[split], cfg.event_decision_threshold)
        for split in ("patient_holdout", "temporal_check")
    }

    # Permutation importance on held-out patients (global, model-level).
    X_test, y_test = _xy(splits["patient_holdout"])
    if len(X_test) > cfg.permutation_max_rows:
        idx = np.random.default_rng(cfg.seed).choice(len(X_test), cfg.permutation_max_rows, replace=False)
        X_perm, y_perm = X_test.iloc[np.sort(idx)], y_test[np.sort(idx)]
    else:
        X_perm, y_perm = X_test, y_test
    perm = permutation_importance(
        regressor, X_perm, y_perm, scoring="neg_mean_absolute_error",
        n_repeats=cfg.permutation_repeats, random_state=cfg.seed,
    )
    permutation = {
        name: {"mean": float(perm.importances_mean[i]), "std": float(perm.importances_std[i])}
        for i, name in enumerate(FEATURE_NAMES)
    }
    used = split_counts(regressor, FEATURE_NAMES)

    holdout = regression_results["patient_holdout"]
    comparisons = {}
    if holdout:
        for baseline in ("persistence", "linear_trend"):
            m, b = holdout["model"]["mae"], holdout[baseline]["mae"]
            comparisons[f"model_vs_{baseline}"] = {
                "model_mae": m, "baseline_mae": b, "model_better": bool(m < b),
                "relative_mae_change_pct": float((m - b) / b * 100.0) if b else None,
            }

    status_counts: dict[str, int] = {}
    for p in patients:
        status_counts[p["synthetic_status"]] = status_counts.get(p["synthetic_status"], 0) + 1
    seeds = sorted({p["provenance"]["seed"] for p in patients if p.get("provenance") and p["provenance"]["seed"] is not None})
    all_cutoffs = windows["cutoff"]
    dataset_description = {
        "database_file": Path(db_path).name,
        "patients_in_database": len(patients),
        "patients_with_cgm": len(observations),
        "synthetic_status_counts": status_counts,
        "all_data_synthetic": all(p["synthetic_status"] != "imported" for p in patients),
        "generator_seeds": seeds,
        "observations_total": int(sum(len(v) for v in observations.values())),
        "observation_range": [str(all_cutoffs.min()), str(all_cutoffs.max())],
        "imports": [
            {"source_name": i["source_name"], "filename": i["filename"], "license_note": i["license_note"],
             "rows_stored": i["rows_stored"]}
            for i in imports
        ],
        "windows_total": int(len(windows)),
        "windows_by_split": {k: int(len(v)) for k, v in splits.items()},
        "windows_with_regression_target": {k: int(v["target_glucose"].notna().sum()) for k, v in splits.items()},
        "windows_with_event_label": {k: int(v["event_label"].notna().sum()) for k, v in splits.items()},
        "train_patients": list(plan.train_patients),
        "test_patients": list(plan.test_patients),
        "temporal_split_times": {k: str(v) for k, v in plan.temporal_split_times.items()},
    }
    training_config = {
        **asdict(cfg),
        "task": {
            "input_window_min": INPUT_WINDOW_MIN,
            "horizon_min": FORECAST_HORIZON_MIN,
            "min_readings_in_window": MIN_READINGS_IN_WINDOW,
            "target_tolerance_min": TARGET_TOLERANCE_MIN,
            "min_future_coverage_for_event_label": MIN_FUTURE_COVERAGE,
            "event_threshold_mg_dl": EVENT_THRESHOLD_MG_DL,
            "event_threshold_note": "Experimental labelling threshold for research only; not a clinical alert level.",
            "regression_target": "glucose at cutoff+120 min, modelled as change from the latest reading",
        },
        "regressor": "sklearn HistGradientBoostingRegressor",
        "classifier": "sklearn HistGradientBoostingClassifier + sigmoid calibration" if classifier is not None else None,
    }
    evaluations = {"regression": regression_results, "event": event_results}
    sidecar = {
        "model_version": model_version,
        "trained_at_utc": trained_at.isoformat(),
        "feature_schema": [asdict(s) for s in FEATURE_SPECS],
        "training_config": training_config,
        "dataset_description": dataset_description,
        "metrics": evaluations,
        "baseline_comparisons": comparisons,
        "classifier_status": classifier_status,
        "permutation_importance": permutation,
        "permutation_importance_rows": int(len(X_perm)),
        "regressor_split_counts": used,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "glucotwin": __version__,
        },
    }
    bundle = {
        "regressor": regressor,
        "classifier": classifier,
        "feature_names": list(FEATURE_NAMES),
        "model_version": model_version,
        "horizon_min": FORECAST_HORIZON_MIN,
        "event_threshold_mg_dl": EVENT_THRESHOLD_MG_DL,
    }
    model_path, sidecar_path = save_artifact(bundle, sidecar, models_dir)

    if write_evaluations:
        conn = connect(db_path)
        try:
            with conn:
                for split, by_method in regression_results.items():
                    for method, metrics in by_method.items():
                        repository.insert_model_evaluation(
                            conn, model_version=model_version, evaluated_at=trained_at,
                            evaluation_split=split, task="regression_120min", method=method,
                            n_samples=metrics["n_samples"], n_patients=metrics["n_patients"],
                            metrics=metrics, artifact_path=model_path.name,
                        )
                for split, by_method in event_results.items():
                    for method, metrics in by_method.items():
                        repository.insert_model_evaluation(
                            conn, model_version=model_version, evaluated_at=trained_at,
                            evaluation_split=split, task="event_120min", method=method,
                            n_samples=metrics["n_samples"], n_patients=metrics["n_patients"],
                            metrics=metrics, artifact_path=model_path.name,
                        )
        finally:
            conn.close()

    return {
        "model_version": model_version,
        "model_path": str(model_path),
        "sidecar_path": str(sidecar_path),
        "sidecar": sidecar,
        "plan": plan,
        "splits": splits,
        "n_train_rows": int(len(X_train)),
    }
