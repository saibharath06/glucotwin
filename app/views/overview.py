"""Overview: cohort size, the selected patient's latest state, forecast, model summary, data quality."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datetime import timedelta  # noqa: E402

import streamlit as st  # noqa: E402

from app import charts, core, ui  # noqa: E402
from glucotwin import repository  # noqa: E402
from glucotwin.config import STALE_AFTER_MIN  # noqa: E402
from glucotwin.ingestion.quality import compute_quality  # noqa: E402
from glucotwin.timeutils import utc_now_naive  # noqa: E402


def model_summary() -> tuple[str, str]:
    version = core.query(repository.latest_model_version)
    if version is None:
        return "Not trained", f"Run <code>{core.TRAIN_CMD}</code>"
    rows = core.query(repository.list_model_evaluations, version)
    by = {(r["evaluation_split"], r["task"], r["method"]): r for r in rows}
    model = by.get(("patient_holdout", "regression_120min", "model"))
    pers = by.get(("patient_holdout", "regression_120min", "persistence"))
    if not model or not pers:
        return version, "No held-out evaluation stored."
    verdict = "better" if model["metrics"]["mae"] < pers["metrics"]["mae"] else "NOT better"
    return (
        f"{model['metrics']['mae']:.1f}",
        f"MAE mg/dL on {model['n_patients']} held-out patients (n={model['n_samples']:,}); "
        f"persistence {pers['metrics']['mae']:.1f} → model is {verdict}",
    )


def render() -> None:
    if not ui.setup("Overview", "Cohort, the selected patient's digital twin, and model status at a glance."):
        return
    rows = core.patients()
    if not rows:
        st.info("The database has no patients yet. Create a synthetic patient in **Patient Registry** "
                f"or rebuild the demo cohort with `{core.BUILD_CMD} --reset`.")
        ui.footer()
        return
    row = ui.need_patient()
    if row is None:
        ui.footer()
        return
    pid = row["patient_id"]
    ui.simulated_banner(row)

    n_syn = sum(1 for r in rows if r["synthetic_status"] != "imported")
    span = core.query(repository.observation_span, pid)
    replay = core.existing_replay(pid)
    snap = core.service().snapshot(pid) if replay or core.query(repository.get_twin_state, pid) else None

    if snap and snap.head_timestamp is not None:
        latest_value, latest_ts = snap.head_glucose, snap.head_timestamp
        clock, clock_label = snap.twin_clock, "twin replay clock"
        freshness = snap.freshness
    else:
        latest_value = None
        latest_ts = span["last"]
        if latest_ts is not None:
            obs = core.query(repository.get_observation_at, pid, latest_ts)
            latest_value = obs["glucose_mg_dl"] if obs else None
        clock, clock_label = utc_now_naive(), "wall clock (UTC)"
        freshness = "no_data" if latest_ts is None else (
            "stale" if clock - latest_ts > timedelta(minutes=STALE_AFTER_MIN) else "fresh")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Patients", f"{len(rows)}", f"{n_syn} synthetic · {len(rows) - n_syn} imported", tone="indigo")
    with c2:
        ui.card("Selected patient", pid, ui.esc(f"{row['display_label']} · age {row['age']} · {row['sex'] or 'sex not recorded'}"))
    with c3:
        ui.card("Latest reading", ui.fmt_num(latest_value), ui.esc(ui.fmt_ts(latest_ts)) if latest_ts else "No readings stored",
                unit="mg/dL" if latest_value is not None else "", tone="indigo")
    with c4:
        age = "" if latest_ts is None else f" · last reading {ui.fmt_age((clock - latest_ts).total_seconds() / 60)} ago"
        ui.card("Data freshness", "", f"{ui.status_pill(freshness)}<br>{ui.esc(clock_label)}{ui.esc(age)}")

    c5, c6 = st.columns([1, 1])
    with c5:
        if snap and snap.current_forecast:
            f = snap.current_forecast
            prob = "" if f["event_probability"] is None else f" · P(>{f['event_threshold_mg_dl']:.0f} in 2 h) {f['event_probability']:.0%}"
            ui.card("Two-hour forecast", f"{f['predicted_glucose']:.0f}",
                    ui.esc(f"for {f['target_time']:%Y-%m-%d %H:%M} · from reading at {f['input_cutoff']:%H:%M}{prob}"),
                    unit="mg/dL", tone="cyan")
        else:
            note = snap.forecast_note if snap else "Start a replay on Patient Digital Twin to generate forecasts."
            ui.card("Two-hour forecast", "None", ui.esc(note), tone="cyan")
    with c6:
        value, sub = model_summary()
        ui.card("Model performance (120-min MAE)", value, sub, tone="cyan")

    st.markdown("#### Data quality")
    obs = core.query(repository.get_observations, pid)
    if obs.empty:
        st.info("No CGM readings stored for this patient. Import a CSV in **Data Explorer**.")
    else:
        frame = obs.assign(patient_id=pid)
        q = compute_quality(frame)[0]
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            ui.card("Stored readings", f"{q.observations:,}", ui.esc(f"{ui.fmt_ts(q.first_timestamp)} → {ui.fmt_ts(q.last_timestamp)}"))
        with q2:
            ui.card("Coverage", f"{q.coverage_pct:.1f}", f"{q.missing_samples:,} of {q.expected_samples:,} 5-min slots empty", unit="%")
        with q3:
            ui.card("Gaps > 7.5 min", f"{len(q.gaps)}", f"longest {q.longest_gap_min:,.0f} min" if q.gaps else "no gaps found")
        with q4:
            if snap:
                qa = snap.quality
                ui.card("Twin stream events", f"{qa['accepted'] + qa['already_stored']:,}",
                        ui.esc(f"processed · {qa['duplicate']} duplicate · {qa['conflict']} conflict · "
                               f"{qa['out_of_order']} late · {qa['invalid']} invalid"))
            else:
                ui.card("Twin stream events", "—", "Twin not started for this patient")
        recent = obs[obs["timestamp"] >= obs["timestamp"].max() - timedelta(hours=24)]
        st.caption("Last 24 hours of stored readings")
        st.plotly_chart(charts.sparkline(recent), width="stretch", config={"displayModeBar": False})
    ui.footer()


render()
