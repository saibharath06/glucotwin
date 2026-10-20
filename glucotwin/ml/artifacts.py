"""Saving, loading and using the trained forecaster.

The artifact is a joblib file holding the fitted estimators plus a JSON sidecar
with everything a reviewer needs without unpickling anything: feature schema,
training config, dataset description, metrics and timestamps.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from glucotwin.config import (
    FORECAST_HORIZON_MIN,
    GLUCOSE_MAX_MG_DL,
    GLUCOSE_MIN_MG_DL,
    MODEL_ARTIFACT_NAME,
    MODELS_DIR,
)
from glucotwin.errors import GlucoTwinError


class ModelNotAvailableError(GlucoTwinError):
    """No trained model artifact exists, or it cannot be loaded."""


def artifact_paths(models_dir: str | Path = MODELS_DIR) -> tuple[Path, Path]:
    base = Path(models_dir)
    return base / f"{MODEL_ARTIFACT_NAME}.joblib", base / f"{MODEL_ARTIFACT_NAME}.json"


def save_artifact(bundle: dict[str, Any], sidecar: dict[str, Any], models_dir: str | Path = MODELS_DIR) -> tuple[Path, Path]:
    model_path, sidecar_path = artifact_paths(models_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return model_path, sidecar_path


def read_sidecar(models_dir: str | Path = MODELS_DIR) -> dict[str, Any] | None:
    _, sidecar_path = artifact_paths(models_dir)
    if not sidecar_path.exists():
        return None
    return json.loads(sidecar_path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Forecast:
    predicted_glucose: float
    predicted_change: float
    event_probability: float | None
    horizon_min: int


@dataclass(frozen=True)
class Contribution:
    feature: str
    value: float | None
    contribution: float
    method: str  # "shap" (local, this prediction) or "permutation_importance" (global)


def split_counts(estimator: Any, feature_names: tuple[str, ...]) -> dict[str, int]:
    """Number of tree splits on each feature in a fitted HistGradientBoosting model.

    A feature with zero splits cannot influence the model's output.
    """
    counts = {name: 0 for name in feature_names}
    predictors = getattr(estimator, "_predictors", None)
    if predictors is None:
        raise AttributeError("estimator does not expose tree structure")
    for iteration in predictors:
        for tree in iteration:
            nodes = tree.nodes
            for idx in nodes["feature_idx"][nodes["is_leaf"] == 0]:
                counts[feature_names[int(idx)]] += 1
    return counts


class Forecaster:
    """A loaded model artifact. Predicts the 120-minute value and, if trained, the event probability."""

    def __init__(self, bundle: dict[str, Any], sidecar: dict[str, Any], model_path: Path) -> None:
        self.regressor = bundle["regressor"]
        self.classifier = bundle.get("classifier")
        self.feature_names: tuple[str, ...] = tuple(bundle["feature_names"])
        self.model_version: str = bundle["model_version"]
        self.horizon_min: int = int(bundle.get("horizon_min", FORECAST_HORIZON_MIN))
        self.event_threshold: float = float(bundle["event_threshold_mg_dl"])
        self.sidecar = sidecar
        self.model_path = model_path
        self._explainer: Any = None
        self._explainer_error: str | None = None

    @classmethod
    def load(cls, models_dir: str | Path = MODELS_DIR) -> Forecaster:
        model_path, sidecar_path = artifact_paths(models_dir)
        if not model_path.exists() or not sidecar_path.exists():
            raise ModelNotAvailableError(
                f"no trained model found in {Path(models_dir)}; run: python scripts/train_model.py"
            )
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        trained_with = sidecar.get("environment", {}).get("scikit_learn")
        if trained_with and trained_with != sklearn.__version__:
            warnings.warn(
                f"model was trained with scikit-learn {trained_with}, running {sklearn.__version__}",
                stacklevel=2,
            )
        try:
            bundle = joblib.load(model_path)
        except Exception as exc:  # corrupted or incompatible pickle
            raise ModelNotAvailableError(f"could not load {model_path}: {exc}") from exc
        if bundle.get("model_version") != sidecar.get("model_version"):
            raise ModelNotAvailableError("model file and JSON sidecar describe different versions")
        return cls(bundle, sidecar, model_path)

    def _frame(self, features: dict[str, float]) -> pd.DataFrame:
        missing = [n for n in self.feature_names if n not in features]
        if missing:
            raise ValueError(f"missing features: {missing}")
        return pd.DataFrame([[features[n] for n in self.feature_names]], columns=list(self.feature_names), dtype=float)

    def predict(self, features: dict[str, float]) -> Forecast:
        frame = self._frame(features)
        delta = float(self.regressor.predict(frame)[0])
        value = float(np.clip(features["latest_glucose"] + delta, GLUCOSE_MIN_MG_DL, GLUCOSE_MAX_MG_DL))
        prob = None
        if self.classifier is not None:
            prob = float(self.classifier.predict_proba(frame)[0, 1])
        return Forecast(value, value - features["latest_glucose"], prob, self.horizon_min)

    def used_features(self) -> dict[str, int]:
        return dict(self.sidecar.get("regressor_split_counts", {}))

    def explain(self, features: dict[str, float], top_k: int = 6) -> list[Contribution]:
        """Top contributions for this prediction.

        Uses SHAP TreeExplainer (local, additive contributions to the predicted change
        in mg/dL) if SHAP imports; otherwise falls back to the global permutation
        importance computed on held-out patients at training time.
        """
        if self._explainer is None and self._explainer_error is None:
            try:
                import shap  # optional dependency

                self._explainer = shap.TreeExplainer(self.regressor)
            except Exception as exc:  # pragma: no cover - depends on environment
                self._explainer_error = str(exc)
        if self._explainer is not None:
            values = np.asarray(self._explainer.shap_values(self._frame(features)))[0]
            items = [
                Contribution(n, features[n] if np.isfinite(features[n]) else None, float(v), "shap")
                for n, v in zip(self.feature_names, values)
            ]
            items.sort(key=lambda c: abs(c.contribution), reverse=True)
            return items[:top_k]
        perm = self.sidecar.get("permutation_importance", {})
        items = [
            Contribution(n, features.get(n), float(perm[n]["mean"]), "permutation_importance")
            for n in self.feature_names if n in perm
        ]
        items.sort(key=lambda c: abs(c.contribution), reverse=True)
        return items[:top_k]

    def shap_base_value(self) -> float | None:
        if self._explainer is None:
            return None
        return float(np.ravel(self._explainer.expected_value)[0])
