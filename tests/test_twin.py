"""Digital-twin engine: ingestion policies, forecasting, staleness, replay and concurrency."""

import threading
from datetime import datetime, timedelta

import pytest

from glucotwin import repository
from glucotwin.db import connect
from glucotwin.errors import UnknownPatientError
from glucotwin.ml.artifacts import Forecaster
from glucotwin.models import PatientProfile
from glucotwin.twin.replay import ReplaySession
from glucotwin.twin.service import TwinService

T0 = datetime(2026, 6, 1, 8, 0, 0)
PID = "GT-TWIN-01"


@pytest.fixture
def forecaster(trained_env):
    return Forecaster.load(trained_env["models"])


@pytest.fixture
def svc(db_path, forecaster):
    conn = connect(db_path)
    with conn:
        repository.insert_patient(conn, PatientProfile(patient_id=PID, display_label="twin test", age=50,
                                                       t2d_status="unknown", synthetic_status="synthetic"), created_at=T0)
    conn.close()
    return TwinService(db_path, forecaster, mode="live")


def feed(svc, n, start=T0, base=120.0):
    out = []
    for i in range(n):
        ts = start + timedelta(minutes=5 * i)
        out.append(svc.ingest_reading(PID, ts, base + i, now=ts))
    return out


def test_first_readings_are_accepted_but_not_forecast(svc):
    outcomes = feed(svc, 8)
    assert [o.status for o in outcomes] == ["accepted"] * 8
    assert all(o.forecast_status == "insufficient_data" for o in outcomes)
    snap = svc.snapshot(PID)
    assert snap.current_forecast is None and "Not enough readings" in snap.forecast_note
    assert snap.quality["forecasts_withheld_insufficient_data"] == 8


def test_forecast_is_stored_with_model_version_and_cutoff(svc, forecaster):
    outcomes = feed(svc, 13)
    last = outcomes[-1]
    assert last.forecast_status == "created" and last.prediction_id is not None
    conn = connect(svc.db_path)
    try:
        pred = repository.get_prediction(conn, last.prediction_id)
    finally:
        conn.close()
    assert pred["model_version"] == forecaster.model_version
    assert pred["input_cutoff"] == last.timestamp
    assert pred["target_time"] == last.timestamp + timedelta(minutes=120)
    assert pred["n_input_readings"] == 13
    assert pred["persistence_glucose"] == 132
    expected = forecaster.predict({k: (float("nan") if v is None else v) for k, v in pred["features"].items()})
    assert pred["predicted_glucose"] == pytest.approx(expected.predicted_glucose)
    snap = svc.snapshot(PID)
    assert snap.current_forecast["id"] == last.prediction_id and snap.freshness == "fresh"


def test_duplicate_and_conflict(svc):
    feed(svc, 3)
    ts = T0 + timedelta(minutes=10)
    dup = svc.ingest_reading(PID, ts, 122.0, now=ts + timedelta(minutes=1))
    conflict = svc.ingest_reading(PID, ts, 180.0, now=ts + timedelta(minutes=1))
    assert dup.status == "duplicate"
    assert conflict.status == "conflict"
    conn = connect(svc.db_path)
    try:
        assert repository.get_observation_at(conn, PID, ts)["glucose_mg_dl"] == 122  # stored value kept
    finally:
        conn.close()
    q = svc.snapshot(PID).quality
    assert q["duplicate"] == 1 and q["conflict"] == 1 and q["accepted"] == 3


def test_out_of_order_reading_is_stored_but_head_does_not_move(svc):
    feed(svc, 4)  # readings at 0, 5, 10, 15 minutes
    head_before = svc.snapshot(PID).head_timestamp
    late_ts = T0 + timedelta(minutes=7)
    late = svc.ingest_reading(PID, late_ts, 150.0, now=T0 + timedelta(minutes=16))
    assert late.status == "out_of_order" and late.forecast_status == "not_at_head"
    snap = svc.snapshot(PID)
    assert snap.head_timestamp == head_before
    conn = connect(svc.db_path)
    try:
        assert repository.get_observation_at(conn, PID, late_ts) is not None
    finally:
        conn.close()


def test_invalid_readings_are_rejected_and_not_stored(svc):
    bad = svc.ingest_reading(PID, T0, 900.0, now=T0)
    future = svc.ingest_reading(PID, T0 + timedelta(hours=2), 120.0, now=T0)
    assert bad.status == "invalid" and future.status == "invalid"
    conn = connect(svc.db_path)
    try:
        assert repository.observation_span(conn, PID)["n"] == 0
    finally:
        conn.close()


def test_stale_stream_shows_no_current_forecast(svc):
    feed(svc, 13)
    head = svc.snapshot(PID).head_timestamp
    assert svc.snapshot(PID).current_forecast is not None
    assert svc.advance_clock(PID, head + timedelta(minutes=14)) == "fresh"
    assert svc.advance_clock(PID, head + timedelta(minutes=16)) == "stale"
    snap = svc.snapshot(PID)
    assert snap.freshness == "stale" and snap.current_forecast is None
    assert snap.latest_prediction is not None  # history is kept, just not shown as current
    assert "does not extrapolate" in snap.forecast_note
    assert snap.quality["stale_transitions"] == 1


def test_reading_that_arrives_stale_is_not_forecast(svc):
    feed(svc, 12)
    ts = T0 + timedelta(minutes=60)
    late = svc.ingest_reading(PID, ts, 140.0, now=ts + timedelta(minutes=30))
    assert late.status == "accepted" and late.forecast_status == "stale_input"


def test_no_model_means_no_forecast(db_path, svc):
    plain = TwinService(db_path, None)
    for i in range(13):
        ts = T0 + timedelta(minutes=5 * i)
        outcome = plain.ingest_reading(PID, ts, 100.0, now=ts)
    assert outcome.forecast_status == "no_model"
    assert "No trained model" in plain.snapshot(PID).forecast_note


def test_unknown_patient(svc):
    with pytest.raises(UnknownPatientError):
        svc.ingest_reading("GT-NOPE-99", T0, 100.0, now=T0)


def test_concurrent_writers_do_not_lose_updates(svc):
    """Regression: twin updates are read-modify-write and must be serialised."""
    stamps = [T0 + timedelta(minutes=5 * i) for i in range(40)]
    late_clock = stamps[-1]
    errors = []

    def worker(chunk):
        try:
            for ts in chunk:
                svc.ingest_reading(PID, ts, 110.0, now=late_clock)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(stamps[i::4],)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    q = svc.snapshot(PID).quality
    assert q["accepted"] + q["out_of_order"] == 40  # every reading counted exactly once


# --- Replay -----------------------------------------------------------------------


def test_replay_controls(trained_copy):
    svc = TwinService(trained_copy["db"], Forecaster.load(trained_copy["models"]))
    pid = trained_copy["cohort"].profiles[0].patient_id
    r = ReplaySession(svc, pid, speed=3)
    assert r.status == "ready" and r.position == 0
    assert r.tick() == []  # not playing: nothing happens
    r.play()
    r.tick()
    assert r.position == 3 and r.status == "playing"
    r.pause()
    assert r.tick() == [] and r.position == 3
    r.resume()
    r.tick()
    assert r.position == 6
    r.step(20)
    snap = svc.snapshot(pid)
    assert snap.head_timestamp == r.timeline["timestamp"].iloc[25].to_pydatetime()
    assert snap.quality["already_stored"] == 26  # replayed rows are not re-inserted
    assert snap.current_forecast is not None
    r.reset()
    assert r.position == 0 and r.status == "ready" and svc.snapshot(pid).head_timestamp is None


def test_replay_is_deterministic(trained_env, tmp_path):
    import shutil
    pid = trained_env["cohort"].profiles[1].patient_id
    results = []
    for name in ("a", "b"):
        db = tmp_path / f"{name}.sqlite"
        shutil.copy(trained_env["db"], db)
        svc = TwinService(db, Forecaster.load(trained_env["models"]))
        r = ReplaySession(svc, pid)
        r.step(60)
        preds = svc.forecast_history(pid)
        results.append([(p["input_cutoff"], round(p["predicted_glucose"], 9), p["created_at"]) for p in preds])
    assert results[0] == results[1] and len(results[0]) > 40


def test_replay_gap_makes_the_twin_stale(trained_copy):
    pid = trained_copy["cohort"].profiles[2].patient_id
    conn = connect(trained_copy["db"])
    with conn:  # cut a 1-hour hole into the stored data
        first = repository.observation_span(conn, pid)["first"]
        conn.execute("DELETE FROM sensor_observations WHERE patient_id = ? AND timestamp > ? AND timestamp <= ?",
                     (pid, repository.to_db_timestamp(first + timedelta(hours=2)),
                      repository.to_db_timestamp(first + timedelta(hours=3))))
    conn.close()
    svc = TwinService(trained_copy["db"], Forecaster.load(trained_copy["models"]))
    r = ReplaySession(svc, pid)
    r.seek_to(first + timedelta(hours=2, minutes=30))
    snap = svc.snapshot(pid)
    assert snap.freshness == "stale" and snap.current_forecast is None
    r.seek_to(first + timedelta(hours=4, minutes=5))  # stream resumes; window refills after 60 minutes
    assert svc.snapshot(pid).freshness == "fresh"


def test_replay_restores_from_persisted_state(trained_copy):
    pid = trained_copy["cohort"].profiles[0].patient_id
    svc = TwinService(trained_copy["db"], Forecaster.load(trained_copy["models"]))
    first = ReplaySession(svc, pid)
    first.step(30)
    second = ReplaySession(svc, pid)  # e.g. after an app restart
    assert second.position == first.position and second.status == "paused"
    second.step(1)
    q = svc.snapshot(pid).quality
    assert q["duplicate"] == 0 and q["already_stored"] == 31
