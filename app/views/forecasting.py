"""Glucose Forecasting: stored forecasts compared retrospectively with the readings observed afterwards."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datetime import timedelta  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts, core, ui  # noqa: E402
from glucotwin import repository  # noqa: E402
from glucotwin.config import EVENT_THRESHOLD_MG_DL, TARGET_TOLERANCE_MIN  # noqa: E402


def match_actuals(preds: pd.DataFrame, obs: pd.DataFrame, observed_until) -> pd.DataFrame:
    """Attach the reading within ±tolerance of each target time, only if the twin has observed it."""
    table = preds.sort_values("target_time").reset_index(drop=True)
    if obs.empty:
        table["actual"] = np.nan
    else:
        o = obs[["timestamp", "glucose_mg_dl"]].rename(columns={"timestamp": "actual_time", "glucose_mg_dl": "actual"})
        table = pd.merge_asof(table, o.sort_values("actual_time"), left_on="target_time", right_on="actual_time",
                              direction="nearest", tolerance=pd.Timedelta(minutes=TARGET_TOLERANCE_MIN))
    unseen = table["target_time"] > pd.Timestamp(observed_until)
    table.loc[unseen, "actual"] = np.nan
    table["status"] = np.where(unseen, "pending: not yet observed",
                               np.where(table["actual"].isna(), "no reading at target time", "observed"))
    table["error"] = table["predicted"] - table["actual"]
    table["persistence_error"] = table["persistence"] - table["actual"]
    table["input_cutoff_str"] = table["input_cutoff"].dt.strftime("%m-%d %H:%M")
    table["actual_str"] = np.where(table["actual"].isna(), table["status"], table["actual"].map(lambda v: f"{v:.0f} mg/dL"))
    return table


def render() -> None:
    if not ui.setup("Glucose Forecasting", "Every stored forecast, checked against the reading actually observed two hours later.",
                    eyebrow="Forecast history"):
        return
    row = ui.need_patient()
    if row is None:
        ui.footer()
        return
    pid = row["patient_id"]
    ui.simulated_banner(row)
    preds = core.query(repository.list_predictions, pid)
    if not preds:
        st.info("No forecasts are stored for this patient yet. Start a replay on **Patient Digital Twin**; each "
                "processed reading with a complete 60-minute window produces one forecast.")
        ui.footer()
        return
    frame = pd.DataFrame([{
        "id": p["id"], "model_version": p["model_version"], "input_cutoff": p["input_cutoff"],
        "target_time": p["target_time"], "predicted": p["predicted_glucose"], "persistence": p["persistence_glucose"],
        "event_probability": p["event_probability"], "n_input_readings": p["n_input_readings"],
    } for p in preds])
    versions = sorted(frame["model_version"].unique())
    if len(versions) > 1:
        version = st.selectbox("Model version", versions, index=len(versions) - 1)
        frame = frame[frame["model_version"] == version]
    snap = core.service().snapshot(pid)
    observed_until = max(filter(None, [snap.head_timestamp, frame["input_cutoff"].max().to_pydatetime()]))
    obs = core.query(repository.get_observations, pid, end=observed_until + timedelta(seconds=1))
    table = match_actuals(frame, obs, observed_until)
    done = table[table["status"] == "observed"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.card("Stored forecasts", f"{len(table):,}", ui.esc(f"{ui.fmt_ts(table['input_cutoff'].min())} → {ui.fmt_ts(table['input_cutoff'].max())}"), tone="indigo")
    with c2:
        ui.card("Checked against actuals", f"{len(done):,}",
                ui.esc(f"{(table['status'] != 'observed').sum():,} pending or without a reading at the target time"))
    if done.empty:
        with c3:
            ui.card("Retrospective MAE", "—", "No forecast has reached its target time yet", tone="cyan")
        with c4:
            ui.card("Persistence MAE", "—", "Same forecasts, flat baseline")
    else:
        mae, pmae = done["error"].abs().mean(), done["persistence_error"].abs().mean()
        with c3:
            ui.card("Retrospective MAE", f"{mae:.1f}", ui.esc(f"model · n={len(done):,} forecasts, 1 patient"), unit="mg/dL", tone="cyan")
        with c4:
            ui.card("Persistence MAE", f"{pmae:.1f}", ui.esc(f"same {len(done):,} targets · model is {'better' if mae < pmae else 'not better'}"), unit="mg/dL")

    side = core.sidecar()
    if side and not done.empty:
        desc = side.get("dataset_description", {})
        if pid in desc.get("train_patients", []):
            st.warning(f"{pid} was a **training** patient for model {side['model_version']}, so these retrospective "
                       "errors are partly in-sample and optimistic. Pick a held-out patient "
                       f"({', '.join(desc.get('test_patients', [])[:4])}…) for an out-of-sample view.",
                       icon=":material/info:")
        elif pid in desc.get("test_patients", []):
            st.caption(f"{pid} was held out from training, so these errors are out-of-sample.")
    window = obs[obs["timestamp"] >= table["input_cutoff"].min() - timedelta(hours=1)]
    st.plotly_chart(charts.forecast_vs_actual(window, table, EVENT_THRESHOLD_MG_DL), width="stretch",
                    config={"displayModeBar": False})
    st.caption(f"Readings are shown only up to {ui.fmt_ts(observed_until)}, the newest reading the twin has observed. "
               "Forecasts whose target lies beyond that are pending and have no error yet.")
    if not done.empty:
        st.markdown("#### Error over time")
        st.plotly_chart(charts.error_over_time(done), width="stretch", config={"displayModeBar": False})

    st.markdown("#### Forecast log")
    show = table.sort_values("input_cutoff", ascending=False)
    st.dataframe(pd.DataFrame({
        "Made from reading (UTC)": show["input_cutoff"].dt.strftime("%Y-%m-%d %H:%M"),
        "Target time": show["target_time"].dt.strftime("%Y-%m-%d %H:%M"),
        "Forecast (mg/dL)": show["predicted"].round(0),
        "Actual (mg/dL)": show["actual"].round(0),
        "Error": show["error"].round(1),
        "Persistence error": show["persistence_error"].round(1),
        "P(event)": show["event_probability"].round(3),
        "Status": show["status"],
        "Model": show["model_version"],
    }), hide_index=True, width="stretch", height=360)

    with st.popover("Clear forecast history", icon=":material/delete:"):
        st.caption(f"Deletes all {len(preds):,} stored forecasts for {pid}. Readings are not touched.")
        sure = st.checkbox("Yes, delete them", key="fc_sure")
        if st.button("Delete forecasts", type="primary", disabled=not sure, key="fc_delete"):
            n = core.write(repository.delete_predictions, pid)
            st.success(f"Deleted {n:,} forecasts.")
            st.rerun()
    ui.footer()


render()
