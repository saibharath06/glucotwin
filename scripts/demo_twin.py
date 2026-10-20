#!/usr/bin/env python3
"""Terminal demo: replay a held-out patient through the digital twin and print the forecasts.

Uses a temporary copy of the database, so the app's data is never changed.
Each line shows a forecast made from the reading at that time and, once two hours
have passed on the simulated clock, the reading that was actually observed.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from glucotwin import repository  # noqa: E402
from glucotwin.config import DEFAULT_DB_PATH, MODELS_DIR  # noqa: E402
from glucotwin.db import connect, init_db  # noqa: E402
from glucotwin.errors import GlucoTwinError  # noqa: E402
from glucotwin.ml.artifacts import Forecaster  # noqa: E402
from glucotwin.twin.replay import ReplaySession  # noqa: E402
from glucotwin.twin.service import TwinService  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--patient", help="patient ID (default: first held-out patient)")
    parser.add_argument("--hours", type=float, default=24.0, help="hours of data to replay (default 24)")
    args = parser.parse_args(argv)

    if not args.db.exists():
        print(f"No database at {args.db}. Run: python scripts/build_demo_db.py", file=sys.stderr)
        return 1
    try:
        model = Forecaster.load(args.models_dir)
    except GlucoTwinError as exc:
        print(f"{exc}", file=sys.stderr)
        return 1
    held_out = model.sidecar["dataset_description"]["test_patients"]
    pid = args.patient or held_out[0]

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "demo_copy.sqlite"
        shutil.copy(args.db, db)
        init_db(db)
        conn = connect(db)
        try:
            if not repository.patient_exists(conn, pid):
                print(f"Patient {pid} not found.", file=sys.stderr)
                return 1
            repository.delete_twin_state(conn, pid)
            conn.commit()
        finally:
            conn.close()

        service = TwinService(db, model)
        replay = ReplaySession(service, pid, restore=False)
        steps = int(args.hours * 12)
        replay.step(steps)
        snap = service.snapshot(pid)
        preds = service.forecast_history(pid)
        conn = connect(db)
        try:
            obs = repository.get_observations(conn, pid, end=snap.head_timestamp + timedelta(seconds=1))
        finally:
            conn.close()

    actual = {row.timestamp.to_pydatetime(): row.glucose_mg_dl for row in obs.itertuples()}
    status = "held out from training" if pid in held_out else "used in training (in-sample)"
    print("GlucoTwin terminal demo - SIMULATED DATA, not medical advice")
    print(f"Model {model.model_version} | patient {pid} ({status})")
    print(f"Replayed {replay.position} stored readings over {args.hours:g} h; twin clock {snap.twin_clock:%Y-%m-%d %H:%M}\n")
    print(f"{'forecast made at':<17} {'now':>5} {'-> target':>10} {'forecast':>9} {'actual':>7} {'error':>6}")
    errors, persistence_errors = [], []
    for p in preds[::12]:  # one line per hour
        a = actual.get(p["target_time"])
        if a is None:
            tail = f"{'pending':>7} {'':>6}"
        else:
            err = p["predicted_glucose"] - a
            tail = f"{a:7.0f} {err:+6.0f}"
        print(f"{p['input_cutoff']:%Y-%m-%d %H:%M} {p['persistence_glucose']:5.0f} {p['target_time'].strftime('%H:%M'):>10} "
              f"{p['predicted_glucose']:9.0f} {tail}")
    for p in preds:
        a = actual.get(p["target_time"])
        if a is not None:
            errors.append(abs(p["predicted_glucose"] - a))
            persistence_errors.append(abs(p["persistence_glucose"] - a))
    print()
    if errors:
        print(f"Checked {len(errors)} forecasts against observed readings: "
              f"model MAE {sum(errors) / len(errors):.1f} mg/dL vs persistence {sum(persistence_errors) / len(persistence_errors):.1f} mg/dL")
    else:
        print("No forecast has reached its target time yet; replay more hours (--hours).")
    if snap.current_forecast:
        f = snap.current_forecast
        prob = "" if f["event_probability"] is None else f", P(any reading > 180 in 2 h) = {f['event_probability']:.0%}"
        print(f"Current forecast: {f['predicted_glucose']:.0f} mg/dL at {f['target_time']:%H:%M}{prob}")
    print("\nOpen the full app with: streamlit run app/Home.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
