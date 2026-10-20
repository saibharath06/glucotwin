"""What-If Simulator: change the model's real inputs and compare the hypothetical forecast with the original.

Scenarios edit the observed 60-minute window (or the prediction time), then
features are recomputed with the same function used in training. Only features the
model was trained on can change the forecast, and the page reports which changed
features the trained trees never split on.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import math  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts, core, ui  # noqa: E402
from glucotwin import repository  # noqa: E402
from glucotwin.config import (  # noqa: E402
    EVENT_THRESHOLD_MG_DL,
    FORECAST_HORIZON_MIN,
    GLUCOSE_MAX_MG_DL,
    GLUCOSE_MIN_MG_DL,
    INPUT_WINDOW_MIN,
    MIN_READINGS_IN_WINDOW,
)
from glucotwin.ml.features import compute_features, window_frame  # noqa: E402

NOT_MODELLED = ("meals or carbohydrates", "insulin or any other medication", "physical activity", "sleep", "stress or illness",
                "HbA1c or other clinical records", "age, sex or diagnosis")


def apply_scenario(window: pd.DataFrame, cutoff: datetime, *, offset: float, tilt: float, shift_h: float,
                   dropout: int) -> tuple[pd.DataFrame, datetime, bool]:
    """Return (scenario window, scenario cutoff, values_were_clipped)."""
    scen = window[["timestamp", "glucose_mg_dl"]].copy().reset_index(drop=True)
    minutes_before = (pd.Timestamp(cutoff) - scen["timestamp"]).dt.total_seconds() / 60.0
    raw = scen["glucose_mg_dl"] + offset - tilt * minutes_before
    clipped = bool(((raw < GLUCOSE_MIN_MG_DL) | (raw > GLUCOSE_MAX_MG_DL)).any())
    scen["glucose_mg_dl"] = raw.clip(GLUCOSE_MIN_MG_DL, GLUCOSE_MAX_MG_DL)
    if dropout > 0 and len(scen) > 1:
        drop_idx = list(range(max(0, len(scen) - 1 - dropout), len(scen) - 1))
        scen = scen.drop(index=drop_idx).reset_index(drop=True)
    scen["timestamp"] = scen["timestamp"] + pd.Timedelta(hours=shift_h)
    return scen, cutoff + timedelta(hours=shift_h), clipped


def pick_cutoff(pid: str) -> datetime | None:
    span = core.query(repository.observation_span, pid)
    if span["n"] == 0:
        return None
    snap = core.service().snapshot(pid)
    choices = ["Twin's latest reading"] if snap.head_timestamp else []
    choices.append("Choose a time")
    mode = st.radio("Forecast from", choices, horizontal=True, key="wi_mode")
    if mode == "Twin's latest reading":
        return snap.head_timestamp
    c1, c2 = st.columns(2)
    default = span["first"] + timedelta(days=1, hours=12) if span["last"] - span["first"] > timedelta(days=2) else span["last"]
    day = c1.date_input("Date (UTC)", value=default.date(), min_value=span["first"].date(), max_value=span["last"].date(), key="wi_day")
    at = c2.time_input("Time (UTC)", value=default.time().replace(second=0), step=timedelta(minutes=5), key="wi_time")
    wanted = datetime.combine(day, at)
    obs = core.query(repository.get_observations, pid, end=wanted + timedelta(seconds=1))
    if obs.empty:
        st.info("No reading at or before that time.")
        return None
    return obs["timestamp"].iloc[-1].to_pydatetime()


def render() -> None:
    if not ui.setup("What-If Simulator", "Change the model's actual inputs and see how the forecast responds.",
                    eyebrow="Hypothetical"):
        return
    row = ui.need_patient()
    if row is None:
        ui.footer()
        return
    pid = row["patient_id"]
    ui.simulated_banner(row)
    st.warning("Scenario results are hypothetical model outputs, not physiological predictions. They must not be used to "
               "change insulin, medication, food or any other treatment.", icon=":material/warning:")
    model, _ = core.forecaster()
    if model is None:
        st.info(f"No trained model is loaded. Train one with `{core.TRAIN_CMD}`.")
        ui.footer()
        return
    cutoff = pick_cutoff(pid)
    if cutoff is None:
        st.info("This patient has no stored readings.")
        ui.footer()
        return
    obs = core.query(repository.get_observations, pid, start=cutoff - timedelta(minutes=INPUT_WINDOW_MIN),
                     end=cutoff + timedelta(seconds=1))
    window = window_frame(obs, cutoff)
    orig_feats, n = compute_features(window, cutoff)
    if n < MIN_READINGS_IN_WINDOW:
        st.info(f"Only {n} readings in the 60 minutes before {ui.fmt_ts(cutoff)}; the model needs {MIN_READINGS_IN_WINDOW}. "
                "Pick another time.")
        ui.footer()
        return

    st.markdown(f"**Observed window:** {n} readings from {ui.fmt_ts(cutoff - timedelta(minutes=INPUT_WINDOW_MIN))} to {ui.fmt_ts(cutoff)} UTC")
    with st.container(border=True):
        st.markdown("**Scenario inputs** — each edits the observed window, then features are recomputed")
        c1, c2, c3 = st.columns(3)
        offset = c1.slider("Shift all readings (mg/dL)", -60, 60, 0, 5, key="wi_offset")
        tilt = c2.slider("Add to recent trend (mg/dL per min)", -2.0, 2.0, 0.0, 0.25, key="wi_tilt",
                         help="Keeps the latest reading fixed and rotates the earlier ones, changing the slope.")
        shift_h = c3.slider("Move to another time of day (hours)", -12, 12, 0, 1, key="wi_shift")
        c4, c5 = st.columns(2)
        dropout = c4.slider("Remove readings before the latest", 0, 8, 0, 1, key="wi_drop",
                            help="Simulates sensor dropout. Lags with no reading become missing (NaN).")
        since = c5.slider("Minutes since the latest reading", 0, 60, 0, 5, key="wi_since",
                          help="Forecasts are always made when a reading arrives, so the model only ever saw 0 here.")

    scen_window, scen_cutoff, clipped = apply_scenario(window, cutoff, offset=offset, tilt=tilt, shift_h=shift_h, dropout=dropout)
    scen_feats, scen_n = compute_features(scen_window, scen_cutoff, as_of=scen_cutoff + timedelta(minutes=since))
    original = model.predict(orig_feats)
    used = model.used_features()

    def same(a, b) -> bool:
        return (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-9

    changed = [k for k in model.feature_names if not same(orig_feats[k], scen_feats[k])]
    unused_changed = [k for k in changed if used.get(k, 0) == 0]

    ui.hypothetical_note("The right-hand forecast comes from edited inputs. It shows how the model responds to "
                         "those inputs, not what would happen to a person.")
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.card("Original forecast", f"{original.predicted_glucose:.0f}",
                ui.esc(f"from observed data · for {cutoff + timedelta(minutes=FORECAST_HORIZON_MIN):%H:%M}"), unit="mg/dL", tone="cyan")
    if scen_n < MIN_READINGS_IN_WINDOW:
        with c2:
            ui.card("Hypothetical forecast", "Withheld",
                    ui.esc(f"{scen_n} readings left in the window; the twin needs {MIN_READINGS_IN_WINDOW}, so it would not forecast."))
        scenario = None
    else:
        scenario = model.predict(scen_feats)
        with c2:
            ui.card("Hypothetical forecast", f"{scenario.predicted_glucose:.0f}", "HYPOTHETICAL · edited inputs", unit="mg/dL")
        with c3:
            ui.card("Difference", f"{scenario.predicted_glucose - original.predicted_glucose:+.1f}", "hypothetical − original", unit="mg/dL")
    if clipped:
        st.caption(f"Some edited readings were clipped to the {GLUCOSE_MIN_MG_DL:.0f}–{GLUCOSE_MAX_MG_DL:.0f} mg/dL validation range.")
    if not changed:
        st.info("No model input has changed yet. Move a slider above.")
    if unused_changed:
        st.info(f"Changed but never used by the trained model (0 tree splits): **{', '.join(unused_changed)}**. "
                "These changes cannot affect the forecast, and the page does not pretend otherwise.")
    if shift_h:
        st.caption("Time of day matters a lot to this model because synthetic meals happen at nearly fixed times. "
                   "That pattern would not hold for real people.")

    if scenario is not None and changed:
        plot_scen = scen_window.assign(timestamp=scen_window["timestamp"] - pd.Timedelta(hours=shift_h))
        st.plotly_chart(charts.whatif_chart(window, plot_scen, cutoff, original.predicted_glucose, scenario.predicted_glucose,
                                            EVENT_THRESHOLD_MG_DL), width="stretch", config={"displayModeBar": False})
        if shift_h:
            st.caption(f"The hypothetical window is drawn on the original time axis; its features use a time of day {shift_h:+d} h later.")

    st.markdown("#### Model inputs")
    st.dataframe(pd.DataFrame([{
        "Feature": k,
        "Original": None if math.isnan(orig_feats[k]) else round(orig_feats[k], 3),
        "Scenario": None if math.isnan(scen_feats[k]) else round(scen_feats[k], 3),
        "Changed": "yes" if k in changed else "",
        "Used by model": "yes" if used.get(k, 0) else "no (0 splits)",
        "Tree splits": used.get(k, 0),
    } for k in model.feature_names]), hide_index=True, width="stretch", height=38 + 35 * len(model.feature_names))
    st.markdown("#### What this model cannot simulate")
    st.markdown("These are **not model inputs**, so the simulator offers no control for them: " + ", ".join(NOT_MODELLED) + ".")
    ui.footer()


render()
