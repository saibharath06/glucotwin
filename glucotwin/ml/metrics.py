"""Evaluation metrics. Every function reports the sample size it was computed on."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, patient_ids: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    per_patient = (
        pd.DataFrame({"pid": patient_ids, "abs": np.abs(err)})
        .groupby("pid")["abs"].agg(["mean", "size"])
    )
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "median_abs_error": float(np.median(np.abs(err))),
        # Quantiles of (actual - predicted): adding them to a forecast gives an empirical band.
        "residual_quantiles": {
            q: float(np.quantile(-err, float(q[1:]) / 100)) for q in ("p10", "p50", "p90")
        },
        "n_samples": int(len(err)),
        "n_patients": int(per_patient.shape[0]),
        "per_patient_mae": {str(k): {"mae": float(v["mean"]), "n": int(v["size"])} for k, v in per_patient.iterrows()},
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    patient_ids: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out: dict[str, Any] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int(len(y_true) - y_true.sum()),
        "base_rate": float(y_true.mean()) if len(y_true) else float("nan"),
        "n_patients": int(len(set(patient_ids))),
        "pr_auc": None,
        "brier": None,
    }
    if y_score is not None and 0 < y_true.sum() < len(y_true):
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
        out["brier"] = float(brier_score_loss(y_true, y_score))
    return out
