"""Patient Registry: search, profile and provenance, clinical records, and a synthetic-patient form."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import re  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import core, ui  # noqa: E402
from glucotwin import repository  # noqa: E402
from glucotwin.errors import GlucoTwinError  # noqa: E402
from glucotwin.models import PATIENT_ID_PATTERN  # noqa: E402
from glucotwin.synthetic.single import build_single_patient, create_single_patient  # noqa: E402
from glucotwin.timeutils import utc_now_naive  # noqa: E402

MEASUREMENTS = [
    ("hba1c", "HbA1c", "%"),
    ("fasting_glucose", "Fasting glucose", "mg/dL"),
    ("egfr", "eGFR", "mL/min/1.73m2"),
    ("ldl_cholesterol", "LDL cholesterol", "mg/dL"),
    ("bmi", "BMI", "kg/m2"),
]
STATUS_LABEL = {
    "type2_diabetes": "Type 2 diabetes", "no_diabetes_recorded": "No diabetes recorded", "unknown": "Unknown",
}


def _seed_from_records(records: list[dict]) -> str | None:
    for r in records:
        m = re.search(r"seed=(\d+)", r["provenance"] or "")
        if m:
            return m.group(1)
    return None


def patient_table(rows: list[dict]) -> None:
    c1, c2 = st.columns([2, 1])
    term = c1.text_input("Search", placeholder="Patient ID or label", key="reg_search").strip().lower()
    statuses = ["simulated_integrated_cohort", "synthetic", "imported"]  # every allowed value, so new patients are never hidden
    chosen = c2.multiselect("Data status", statuses, default=statuses, key="reg_status")
    shown = [
        r for r in rows
        if r["synthetic_status"] in chosen
        and (not term or term in r["patient_id"].lower() or term in r["display_label"].lower())
    ]
    if not shown:
        st.info("No patients match this search.")
        return
    frame = pd.DataFrame([{
        "Patient ID": r["patient_id"], "Label": r["display_label"], "Age": r["age"],
        "Sex": r["sex"] or "not recorded", "T2D status": STATUS_LABEL.get(r["t2d_status"], r["t2d_status"]),
        "Data status": r["synthetic_status"], "CGM readings": r["observation_count"],
        "Clinical records": r["clinical_record_count"],
    } for r in shown])
    event = st.dataframe(frame, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key="reg_table", height=min(38 + 35 * len(frame), 420))
    st.caption(f"{len(shown)} of {len(rows)} patients · select a row to open it")
    picked = event.selection.rows if event and event.selection else []
    pid = frame.iloc[picked[0]]["Patient ID"] if picked else None
    # Apply a row click once; a stale table selection must not override the sidebar later.
    if pid is not None and pid != st.session_state.get("reg_last_pick"):
        st.session_state["reg_last_pick"] = pid
        if pid != core.selected_patient():
            core.set_selected_patient(pid)
            st.rerun()


def detail(row: dict) -> None:
    pid = row["patient_id"]
    records = core.query(repository.get_clinical_records, pid)
    prov = core.query(repository.get_patient_provenance, pid)
    span = core.query(repository.observation_span, pid)
    st.markdown(f"### {pid} · {row['display_label']}")
    ui.simulated_banner(row)
    left, right = st.columns(2)
    with left:
        st.markdown("**Profile**")
        ui.kv([
            ("Age", row["age"]),
            ("Sex", row["sex"] or ui.not_recorded()),
            ("T2D status", STATUS_LABEL.get(row["t2d_status"], row["t2d_status"])),
            ("Registered", row["created_at"].replace("T", " ")),
            ("CGM readings", f"{span['n']:,}"),
            ("CGM span", f"{ui.fmt_ts(span['first'])} → {ui.fmt_ts(span['last'])}" if span["n"] else ui.not_recorded()),
        ])
    with right:
        st.markdown("**Provenance**")
        seed = prov["seed"] if prov and prov["seed"] is not None else _seed_from_records(records)
        ui.kv([
            ("Data status", row["synthetic_status"]),
            ("Synthetic", "yes — fictional patient" if core.is_synthetic(row) else "no — imported"),
            ("Generator", prov["generator"] if prov else ui.not_recorded()),
            ("Seed", seed if seed is not None else ui.not_recorded()),
            ("Created via", prov["created_via"] if prov else ui.not_recorded()),
            ("Notes", prov["notes"] if prov and prov["notes"] else ui.not_recorded()),
        ])

    st.markdown("**Latest measurements**")
    latest = {}
    for r in records:
        latest[r["record_type"]] = r  # records are ordered by time, so the last one wins
    meas = []
    for key, label, unit in MEASUREMENTS:
        r = latest.get(key)
        meas.append({
            "Measurement": label,
            "Value": f"{r['value_num']:g}" if r else "not recorded",
            "Unit": r["unit"] if r else unit,
            "Recorded (UTC)": r["recorded_at"].replace("T", " ") if r else "not recorded",
        })
    st.dataframe(pd.DataFrame(meas), hide_index=True, width="stretch")

    st.markdown("**All clinical records**")
    if not records:
        st.info("No clinical records are stored for this patient.")
    else:
        st.dataframe(pd.DataFrame([{
            "Type": r["record_type"],
            "Value": f"{r['value_num']:g}" if r["value_num"] is not None else r["value_text"],
            "Unit": r["unit"] or "—",
            "Recorded (UTC)": r["recorded_at"].replace("T", " "),
            "Provenance": r["provenance"],
        } for r in records]), hide_index=True, width="stretch")


def next_free_id(rows: list[dict]) -> str:
    used = {r["patient_id"] for r in rows}
    n = 1
    while f"GT-SYN-{n:04d}" in used:
        n += 1
    return f"GT-SYN-{n:04d}"


def create_form(rows: list[dict]) -> None:
    with st.expander("Create a synthetic demo patient", icon=":material/person_add:"):
        st.caption("Generates a fictional patient with the same synthetic EHR and CGM generators as the demo cohort. "
                   "Age, sex and diagnosis come from the generator (seeded) so the records stay internally consistent.")
        with st.form("create_patient", clear_on_submit=False):
            c1, c2 = st.columns(2)
            pid = c1.text_input("Patient ID", value=next_free_id(rows), key="reg_new_id", help="3–40 characters: letters, digits, _ and -")
            label = c2.text_input("Display label", value="Synthetic demo patient")
            c3, c4 = st.columns(2)
            seed = c3.number_input("Seed", min_value=0, max_value=2**31 - 1, value=42, step=1)
            days = c4.number_input("Days of CGM", min_value=1, max_value=30, value=7, step=1)
            preview = st.form_submit_button("Preview patient", icon=":material/visibility:", key="reg_preview")
        if preview:
            errors = []
            if not re.fullmatch(PATIENT_ID_PATTERN, pid.strip()):
                errors.append("Patient ID must be 3–40 characters of letters, digits, _ or -, starting with a letter or digit.")
            if pid.strip() in {r["patient_id"] for r in rows}:
                errors.append(f"Patient ID {pid.strip()} already exists.")
            if not label.strip():
                errors.append("Display label is required.")
            if errors:
                for e in errors:
                    st.error(e)
                st.session_state.pop("reg_pending", None)
            else:
                try:
                    st.session_state["reg_pending"] = build_single_patient(
                        pid.strip(), label.strip(), seed=int(seed), days=int(days))
                except GlucoTwinError as exc:
                    st.error(str(exc))
        pending = st.session_state.get("reg_pending")
        if pending is not None:
            p = pending.profile
            st.markdown(f"**Preview:** {ui.esc(p.patient_id)} · age {p.age} · {p.sex} · "
                        f"{STATUS_LABEL[p.t2d_status]} · {len(pending.records)} clinical records · "
                        f"{len(pending.cgm):,} CGM readings over {pending.days} days (seed {pending.seed})")
            ok = st.checkbox("I understand this creates a fictional patient in the local database.", key="reg_confirm")
            b1, b2 = st.columns([1, 4])
            if b1.button("Create patient", type="primary", disabled=not ok, key="reg_create"):
                with st.spinner("Validating and importing synthetic CGM…"):
                    try:
                        summary = create_single_patient(core.db_path(), pending, created_at=utc_now_naive())
                    except GlucoTwinError as exc:
                        st.error(f"Patient not created: {exc}")
                    else:
                        st.session_state.pop("reg_pending", None)
                        core.set_selected_patient(p.patient_id)
                        st.session_state["reg_flash"] = (
                            f"Created {p.patient_id}: {summary.rows_inserted:,} CGM readings stored (import #{summary.import_id}).")
                        st.rerun()
            if b2.button("Discard preview", key="reg_discard"):
                st.session_state.pop("reg_pending", None)
                st.rerun()


def render() -> None:
    if not ui.setup("Patient Registry", "Search patients, inspect profiles and provenance, and create synthetic demo patients."):
        return
    if flash := st.session_state.pop("reg_flash", None):
        st.success(flash)
    rows = core.patients()
    create_form(rows)
    if not rows:
        st.info("No patients are registered. Use the form above or rebuild the demo cohort with "
                f"`{core.BUILD_CMD} --reset`.")
        ui.footer()
        return
    patient_table(rows)
    row = core.patient(core.selected_patient()) if core.selected_patient() else None
    if row:
        st.divider()
        detail(row)
    ui.footer()


render()
