"""Patient Digital Twin: deterministic live replay with forecast, quality state and explanations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import math  # noqa: E402
from datetime import timedelta  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts, core, ui  # noqa: E402
from glucotwin.config import EVENT_THRESHOLD_MG_DL, FORECAST_HORIZON_MIN, MIN_READINGS_IN_WINDOW, STALE_AFTER_MIN  # noqa: E402

SPEEDS = {"1× (5 min per tick)": 1, "6× (30 min per tick)": 6, "12× (1 h per tick)": 12, "36× (3 h per tick)": 36}
TICK_SECONDS = 1.0


def band_from_sidecar() -> tuple[float, float] | None:
    side = core.sidecar()
    try:
        q = side["metrics"]["regression"]["patient_holdout"]["model"]["residual_quantiles"]
        return float(q["p10"]), float(q["p90"])
    except (KeyError, TypeError):
        return None


def controls(replay) -> None:
    c1, c2, c3, c4, c5 = st.columns([1.1, 1, 1, 1.6, 1])
    playing = replay.status == "playing"
    if playing:
        c1.button("Pause", icon=":material/pause:", on_click=replay.pause, width="stretch", key="tw_pause")
    else:
        label = "Resume" if replay.status == "paused" else "Play"
        c1.button(label, icon=":material/play_arrow:", type="primary", width="stretch", key="tw_play",
                  on_click=replay.resume if replay.status == "paused" else replay.play,
                  disabled=replay.status == "finished")
    c2.button("Step 5 min", icon=":material/skip_next:", width="stretch", key="tw_step",
              on_click=lambda: replay.step(1), disabled=playing or replay.status == "finished")
    c3.button("+1 hour", icon=":material/fast_forward:", width="stretch", key="tw_hour",
              on_click=lambda: replay.step(12), disabled=playing or replay.status == "finished")
    names = list(SPEEDS)
    current = next((n for n, v in SPEEDS.items() if v == replay.speed), names[0])
    choice = c4.selectbox("Speed", names, index=names.index(current), label_visibility="collapsed", key="tw_speed")
    if SPEEDS[choice] != replay.speed:
        replay.set_speed(SPEEDS[choice])
    with c5.popover("Reset", icon=":material/restart_alt:", width="stretch"):
        st.caption("Rewinds the replay to the first stored reading and clears the twin state.")
        clear = st.checkbox("Also delete this patient's stored forecasts", key="tw_clear")
        if st.button("Confirm reset", type="primary", key="tw_reset"):
            replay.reset(clear_predictions=clear)
            st.rerun()


def explain(forecast: dict) -> None:
    model, _ = core.forecaster()
    if model is None:
        return
    feats = {k: (math.nan if v is None else float(v)) for k, v in forecast["features"].items()}
    contribs = model.explain(feats, top_k=6)
    if not contribs:
        st.caption("No feature contributions available.")
        return
    method = contribs[0].method
    labels = [f"{c.feature} = {'NaN' if c.value is None else f'{c.value:.2f}'}" for c in contribs]
    if method == "shap":
        st.caption("SHAP contributions to the **predicted 2-hour change** (mg/dL) for this forecast. "
                   "They explain the model's arithmetic, not physiology.")
        x_title = "Contribution to predicted change (mg/dL)"
    else:
        st.caption("SHAP is unavailable, so this shows **global** permutation importance from held-out patients "
                   "(increase in MAE when the feature is shuffled). It is not specific to this forecast.")
        x_title = "Permutation importance (MAE increase, mg/dL)"
    st.plotly_chart(charts.horizontal_bars(labels, [c.contribution for c in contribs], x_title=x_title,
                                           signed=method == "shap"), width="stretch", config={"displayModeBar": False})
    base = model.shap_base_value()
    if base is not None:
        st.caption(f"Model base change {base:+.1f} mg/dL + contributions = predicted change "
                   f"{forecast['predicted_glucose'] - forecast['persistence_glucose']:+.1f} mg/dL.")


def panel(pid: str) -> None:
    replay = core.replay_for(pid)
    was_playing = replay.status == "playing"
    replay.tick()
    if was_playing and replay.status == "finished":
        st.rerun(scope="app")
    snap = core.service().snapshot(pid)

    st.progress(replay.progress, text=(
        f"Replay {replay.status} · clock {ui.fmt_ts(replay.clock)} · {replay.position:,} of {replay.total:,} stored readings fed"))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Latest reading", ui.fmt_num(snap.head_glucose), ui.esc(ui.fmt_ts(snap.head_timestamp)),
                unit="mg/dL" if snap.head_glucose is not None else "", tone="indigo")
    with c2:
        slope = snap.trend.get("slope_15") if snap.trend else None
        arrow = "" if slope is None else ("↑" if slope > 1 else "↓" if slope < -1 else "→")
        ui.card("Trend (15 min)", "—" if slope is None else f"{arrow} {slope:+.1f}",
                ui.esc(f"{snap.window_readings} of 13 readings in the last 60 min"), unit="mg/dL/min" if slope is not None else "")
    with c3:
        mins = snap.minutes_since_last_reading
        ui.card("Freshness", "", f"{ui.status_pill(snap.freshness)}<br>"
                + ui.esc("no readings yet" if mins is None else f"{mins:.0f} min since last reading (stale after {STALE_AFTER_MIN})"))
    with c4:
        f = snap.current_forecast
        if f:
            prob = "" if f["event_probability"] is None else f" · P(any >{EVENT_THRESHOLD_MG_DL:.0f}) {f['event_probability']:.0%}"
            ui.card("Forecast at +2 h", f"{f['predicted_glucose']:.0f}", ui.esc(f"for {f['target_time']:%H:%M}{prob}"),
                    unit="mg/dL", tone="cyan")
        else:
            ui.card("Forecast at +2 h", "None", ui.esc(snap.forecast_note), tone="cyan")

    band = band_from_sidecar()
    fig = charts.twin_chart(snap.history, head=snap.head_timestamp, clock=snap.twin_clock, forecast=snap.current_forecast,
                            band=band, threshold=EVENT_THRESHOLD_MG_DL, horizon_min=FORECAST_HORIZON_MIN)
    if snap.twin_clock:
        fig.update_xaxes(range=[snap.twin_clock - timedelta(hours=6), snap.twin_clock + timedelta(minutes=FORECAST_HORIZON_MIN + 15)])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="tw_chart")
    if band and snap.current_forecast:
        st.caption(f"Cyan band: 10th–90th percentile of errors on held-out synthetic patients "
                   f"({band[0]:+.0f} to {band[1]:+.0f} mg/dL). Not a calibrated interval for this forecast.")
    st.caption(snap.forecast_note)

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("#### Top contributing features")
        if snap.current_forecast:
            explain(snap.current_forecast)
        else:
            st.info("Contributions appear when there is a current forecast.")
    with right:
        st.markdown("#### Stream events")
        q = snap.quality
        st.dataframe(pd.DataFrame([
            ("Replayed / accepted readings", q["already_stored"] + q["accepted"]),
            ("Duplicates ignored", q["duplicate"]), ("Conflicts rejected", q["conflict"]),
            ("Late (out-of-order) stored", q["out_of_order"]), ("Invalid rejected", q["invalid"]),
            ("Forecasts created", q["forecasts_created"]),
            (f"Withheld: fewer than {MIN_READINGS_IN_WINDOW} readings", q["forecasts_withheld_insufficient_data"]),
            ("Withheld: reading arrived stale", q["forecasts_withheld_stale_input"]),
            ("Times the stream went stale", q["stale_transitions"]),
        ], columns=["Event", "Count"]), hide_index=True, width="stretch")
        if replay.last_outcomes:
            st.caption("Last step: " + " | ".join(o.message for o in replay.last_outcomes[-3:]))


def render() -> None:
    if not ui.setup("Patient Digital Twin", "Replay stored readings through the twin and watch the 2-hour forecast update.",
                    eyebrow="Live replay"):
        return
    row = ui.need_patient()
    if row is None:
        ui.footer()
        return
    pid = row["patient_id"]
    ui.simulated_banner(row)
    model, _ = core.forecaster()
    if model is None:
        st.warning(f"No trained model is loaded, so the twin tracks readings but makes no forecasts. "
                   f"Train one with `{core.TRAIN_CMD}`.")
    replay = core.replay_for(pid)
    if replay.total == 0:
        st.info("This patient has no stored CGM readings to replay. Import a CSV in **Data Explorer**.")
        ui.footer()
        return
    controls(replay)
    run_every = TICK_SECONDS if replay.status == "playing" else None
    st.fragment(run_every=run_every)(panel)(pid)
    ui.footer()


render()
