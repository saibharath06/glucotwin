"""Digital-twin engine: per-patient state, incremental ingestion and forecasting.

Policies (each one is explicit and counted in the twin's quality indicators):

* invalid reading (out of range, non-finite, future timestamp): rejected, not stored.
* duplicate (same timestamp, same value to the nearest mg/dL, at or behind the head):
  ignored.
* already stored (same timestamp and value, ahead of the head): this happens when
  stored data is replayed. Nothing is written; the twin head advances.
* conflict (same timestamp, different value): rejected; the stored value is kept.
* out of order (new timestamp at or behind the head): stored as a late reading,
  but the head does not move, no forecast is issued, and past forecasts are not
  rewritten. Forecasts are only issued at the head of the stream.
* stale stream: if the newest reading is older than STALE_AFTER_MIN on the twin
  clock, the twin is 'stale' and exposes no current forecast. It never
  extrapolates a stream that has stopped.
* missing data: if the 60-minute window holds fewer than MIN_READINGS_IN_WINDOW
  readings, no forecast is issued (no imputation).

The twin clock is supplied by the caller. In replay mode it is the simulated time,
so a replay is fully deterministic and independent of the wall clock.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import ValidationError

from glucotwin import repository
from glucotwin.config import (
    FORECAST_HORIZON_MIN,
    FUTURE_TOLERANCE_MIN,
    INPUT_WINDOW_MIN,
    MIN_READINGS_IN_WINDOW,
    STALE_AFTER_MIN,
    TWIN_HISTORY_MIN,
)
from glucotwin.db import connect
from glucotwin.errors import UnknownPatientError
from glucotwin.ml.artifacts import Forecaster
from glucotwin.ml.features import compute_features
from glucotwin.models import SensorObservation
from glucotwin.timeutils import utc_now_naive

IngestStatus = Literal["accepted", "already_stored", "duplicate", "conflict", "out_of_order", "invalid"]
ForecastStatus = Literal[
    "created", "reused", "insufficient_data", "no_model", "stale_input", "not_at_head", "not_attempted"
]
QUALITY_COUNTERS: tuple[str, ...] = (
    "accepted", "already_stored", "duplicate", "conflict", "out_of_order", "invalid",
    "forecasts_created", "forecasts_withheld_insufficient_data", "forecasts_withheld_stale_input",
    "stale_transitions",
)


@dataclass(frozen=True)
class IngestOutcome:
    status: IngestStatus
    message: str
    timestamp: datetime | None
    glucose_mg_dl: float | None
    forecast_status: ForecastStatus = "not_attempted"
    prediction_id: int | None = None


@dataclass
class TwinSnapshot:
    patient_id: str
    twin_clock: datetime | None
    head_timestamp: datetime | None
    head_glucose: float | None
    freshness: str
    minutes_since_last_reading: float | None
    readings_processed: int
    history: pd.DataFrame
    trend: dict[str, float | None]
    quality: dict[str, int]
    window_readings: int
    latest_prediction: dict[str, Any] | None
    current_forecast: dict[str, Any] | None
    forecast_note: str
    last_message: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@contextmanager
def _immediate(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Transaction that takes the write lock before the twin state is read.

    Twin updates are read-modify-write. With SQLite's default deferred
    transactions two writers (for example two browser tabs) could both read the
    same state and one update would be lost; BEGIN IMMEDIATE serialises them.
    """
    conn.isolation_level = None
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def _freshness(head: datetime | None, clock: datetime | None, stale_after_min: int) -> str:
    if head is None or clock is None:
        return "no_data"
    return "stale" if (clock - head) > timedelta(minutes=stale_after_min) else "fresh"


def _clean(value: float) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)


class TwinService:
    def __init__(
        self,
        db_path: str | Path,
        forecaster: Forecaster | None,
        *,
        mode: Literal["replay", "live"] = "replay",
        stale_after_min: int = STALE_AFTER_MIN,
    ) -> None:
        self.db_path = Path(db_path)
        self.forecaster = forecaster
        self.mode = mode
        self.stale_after_min = stale_after_min

    # -- internal state helpers -------------------------------------------------

    def _load_state(self, conn, patient_id: str) -> dict[str, Any]:
        if not repository.patient_exists(conn, patient_id):
            raise UnknownPatientError(f"patient {patient_id!r} does not exist")
        row = repository.get_twin_state(conn, patient_id)
        if row is None:
            return {
                "twin_clock": None, "head_timestamp": None, "head_glucose": None,
                "readings_processed": 0, "freshness": "no_data", "latest_prediction_id": None,
                "state": {"quality": {k: 0 for k in QUALITY_COUNTERS}, "trend": {}, "last_message": None,
                          "forecast_status": None},
            }
        row["state"].setdefault("quality", {})
        for key in QUALITY_COUNTERS:
            row["state"]["quality"].setdefault(key, 0)
        return row

    def _save_state(self, conn, patient_id: str, st: dict[str, Any]) -> None:
        clock = st["twin_clock"] or st["head_timestamp"] or utc_now_naive()
        repository.upsert_twin_state(
            conn, patient_id,
            twin_clock=clock,
            head_timestamp=st["head_timestamp"],
            head_glucose=st["head_glucose"],
            readings_processed=st["readings_processed"],
            freshness=st["freshness"],
            latest_prediction_id=st["latest_prediction_id"],
            state=st["state"],
            updated_at=clock if self.mode == "replay" else utc_now_naive(),
        )

    # -- public API ----------------------------------------------------------------

    def ingest_reading(
        self,
        patient_id: str,
        timestamp: datetime,
        glucose_mg_dl: float,
        *,
        now: datetime | None = None,
        original_unit: str = "mg/dL",
        source: str = "twin:live",
    ) -> IngestOutcome:
        """Validate, store and process one reading. `now` is the twin clock (defaults to UTC now)."""
        clock = now if now is not None else utc_now_naive()
        conn = connect(self.db_path)
        try:
            with _immediate(conn):
                st = self._load_state(conn, patient_id)
                quality = st["state"]["quality"]
                outcome = self._ingest(conn, patient_id, st, timestamp, glucose_mg_dl, clock, original_unit, source)
                quality[outcome.status] += 1
                st["twin_clock"] = max(clock, st["twin_clock"]) if st["twin_clock"] else clock
                new_fresh = _freshness(st["head_timestamp"], st["twin_clock"], self.stale_after_min)
                if st["freshness"] == "fresh" and new_fresh == "stale":
                    quality["stale_transitions"] += 1
                st["freshness"] = new_fresh
                st["state"]["last_message"] = outcome.message
                st["state"]["forecast_status"] = outcome.forecast_status
                self._save_state(conn, patient_id, st)
        finally:
            conn.close()
        return outcome

    def _ingest(self, conn, patient_id, st, timestamp, glucose, clock, original_unit, source) -> IngestOutcome:
        try:
            obs = SensorObservation(
                patient_id=patient_id, timestamp=timestamp, glucose_mg_dl=glucose,
                original_unit=original_unit, source=source,
            )
        except ValidationError as exc:
            return IngestOutcome("invalid", f"rejected: {exc.errors()[0]['msg']}", timestamp, None)
        if obs.timestamp > clock + timedelta(minutes=FUTURE_TOLERANCE_MIN):
            return IngestOutcome("invalid", f"rejected: timestamp {obs.timestamp} is after the twin clock {clock}",
                                 obs.timestamp, obs.glucose_mg_dl)
        head = st["head_timestamp"]
        existing = repository.get_observation_at(conn, patient_id, obs.timestamp)
        if existing is not None:
            if round(existing["glucose_mg_dl"]) != round(obs.glucose_mg_dl):
                return IngestOutcome(
                    "conflict",
                    f"rejected: {obs.timestamp} already stored as {existing['glucose_mg_dl']:.0f} mg/dL; "
                    f"incoming {obs.glucose_mg_dl:.0f} mg/dL conflicts",
                    obs.timestamp, obs.glucose_mg_dl,
                )
            if head is not None and obs.timestamp <= head:
                return IngestOutcome("duplicate", f"ignored duplicate reading at {obs.timestamp}",
                                     obs.timestamp, obs.glucose_mg_dl)
            status: IngestStatus = "already_stored"
        else:
            repository.insert_observations(conn, patient_id, [(
                patient_id, repository.to_db_timestamp(obs.timestamp), float(obs.glucose_mg_dl),
                "mg/dL", obs.original_unit, obs.source, "valid",
            )])
            if head is not None and obs.timestamp <= head:
                return IngestOutcome(
                    "out_of_order",
                    f"stored late reading at {obs.timestamp} (head is {head}); no forecast issued",
                    obs.timestamp, obs.glucose_mg_dl, "not_at_head",
                )
            status = "accepted"

        # The reading is the new head of the stream.
        st["head_timestamp"] = obs.timestamp
        st["head_glucose"] = float(obs.glucose_mg_dl)
        st["readings_processed"] += 1
        forecast_status, prediction_id, trend = self._forecast_at_head(conn, patient_id, obs.timestamp, clock, st)
        st["state"]["trend"] = trend
        if prediction_id is not None:
            st["latest_prediction_id"] = prediction_id
        verb = "accepted" if status == "accepted" else "replayed stored reading"
        return IngestOutcome(status, f"{verb} {obs.glucose_mg_dl:.0f} mg/dL at {obs.timestamp}; forecast: {forecast_status}",
                             obs.timestamp, obs.glucose_mg_dl, forecast_status, prediction_id)

    def _forecast_at_head(self, conn, patient_id, head, clock, st) -> tuple[ForecastStatus, int | None, dict]:
        window = repository.get_observations(
            conn, patient_id, start=head - timedelta(minutes=INPUT_WINDOW_MIN), end=head + timedelta(seconds=1)
        )
        feats, n = compute_features(window, head)
        trend = {
            "slope_15": _clean(feats["slope_15"]), "slope_60": _clean(feats["slope_60"]),
            "mean_60": _clean(feats["mean_60"]), "std_60": _clean(feats["std_60"]),
            "n_readings_60": n,
        }
        quality = st["state"]["quality"]
        if n < MIN_READINGS_IN_WINDOW:
            quality["forecasts_withheld_insufficient_data"] += 1
            return "insufficient_data", None, trend
        if (clock - head) > timedelta(minutes=self.stale_after_min):
            quality["forecasts_withheld_stale_input"] += 1
            return "stale_input", None, trend
        if self.forecaster is None:
            return "no_model", None, trend
        forecast = self.forecaster.predict(feats)
        pred_id, created = repository.insert_prediction(
            conn,
            patient_id=patient_id,
            model_version=self.forecaster.model_version,
            input_cutoff=head,
            target_time=head + timedelta(minutes=FORECAST_HORIZON_MIN),
            horizon_min=FORECAST_HORIZON_MIN,
            predicted_glucose=forecast.predicted_glucose,
            persistence_glucose=feats["latest_glucose"],
            event_probability=forecast.event_probability,
            event_threshold_mg_dl=self.forecaster.event_threshold,
            n_input_readings=n,
            features={k: _clean(v) for k, v in feats.items()},
            mode=self.mode,
            created_at=clock,
        )
        if created:
            quality["forecasts_created"] += 1
        return ("created" if created else "reused"), pred_id, trend

    def advance_clock(self, patient_id: str, now: datetime) -> str:
        """Move the twin clock forward without a reading and recompute freshness."""
        conn = connect(self.db_path)
        try:
            with _immediate(conn):
                st = self._load_state(conn, patient_id)
                if st["twin_clock"] is not None and now < st["twin_clock"]:
                    return st["freshness"]
                st["twin_clock"] = now
                new_fresh = _freshness(st["head_timestamp"], now, self.stale_after_min)
                if st["freshness"] == "fresh" and new_fresh == "stale":
                    st["state"]["quality"]["stale_transitions"] += 1
                    st["state"]["last_message"] = (
                        f"no reading for more than {self.stale_after_min} min; forecast withheld"
                    )
                st["freshness"] = new_fresh
                self._save_state(conn, patient_id, st)
                return new_fresh
        finally:
            conn.close()

    def reset(self, patient_id: str, *, clear_predictions: bool = False) -> None:
        conn = connect(self.db_path)
        try:
            with _immediate(conn):
                if clear_predictions:
                    repository.delete_predictions(conn, patient_id)
                repository.delete_twin_state(conn, patient_id)
        finally:
            conn.close()

    def snapshot(self, patient_id: str, now: datetime | None = None) -> TwinSnapshot:
        """Read-only view of the twin. `now` overrides the stored twin clock for freshness."""
        conn = connect(self.db_path)
        try:
            st = self._load_state(conn, patient_id)
            head = st["head_timestamp"]
            clock = now or st["twin_clock"]
            freshness = _freshness(head, clock, self.stale_after_min)
            history = pd.DataFrame(columns=["timestamp", "glucose_mg_dl", "original_unit", "source", "quality_status"])
            window_n = 0
            if head is not None:
                history = repository.get_observations(
                    conn, patient_id, start=head - timedelta(minutes=TWIN_HISTORY_MIN), end=head + timedelta(seconds=1)
                )
                window_n = int((history["timestamp"] >= head - timedelta(minutes=INPUT_WINDOW_MIN)).sum())
            latest = repository.get_prediction(conn, st["latest_prediction_id"]) if st["latest_prediction_id"] else None
        finally:
            conn.close()

        current, note = None, ""
        if head is None:
            note = "No readings processed yet."
        elif freshness == "stale":
            note = (f"Stream is stale: last reading {((clock - head).total_seconds() / 60):.0f} min ago. "
                    "No current forecast is shown; the twin does not extrapolate a stopped stream.")
        elif latest is None or latest["input_cutoff"] != head:
            status = st["state"].get("forecast_status")
            note = {
                "insufficient_data": f"Not enough readings in the last {INPUT_WINDOW_MIN} min "
                                     f"(need {MIN_READINGS_IN_WINDOW}); no forecast.",
                "no_model": "No trained model is loaded; run python scripts/train_model.py.",
                "stale_input": "The newest reading arrived too late to forecast from.",
            }.get(status or "", "No forecast for the newest reading.")
        else:
            current = latest
            note = f"Forecast from the reading at {head:%Y-%m-%d %H:%M} (model {latest['model_version']})."
        return TwinSnapshot(
            patient_id=patient_id,
            twin_clock=clock,
            head_timestamp=head,
            head_glucose=st["head_glucose"],
            freshness=freshness,
            minutes_since_last_reading=(clock - head).total_seconds() / 60 if head and clock else None,
            readings_processed=st["readings_processed"],
            history=history,
            trend=st["state"].get("trend", {}),
            quality=dict(st["state"]["quality"]),
            window_readings=window_n,
            latest_prediction=latest,
            current_forecast=current,
            forecast_note=note,
            last_message=st["state"].get("last_message"),
        )

    def forecast_history(self, patient_id: str, *, up_to: datetime | None = None) -> list[dict[str, Any]]:
        conn = connect(self.db_path)
        try:
            return repository.list_predictions(conn, patient_id, up_to_cutoff=up_to)
        finally:
            conn.close()
