"""Data Explorer: validate and import CSV files (preview first, confirm before writing) and browse stored readings."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import io  # noqa: E402
from datetime import datetime, time, timedelta  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts, core, ui  # noqa: E402
from glucotwin import repository  # noqa: E402
from glucotwin.config import DEMO_DATA_DIR, EVENT_THRESHOLD_MG_DL  # noqa: E402
from glucotwin.errors import GlucoTwinError  # noqa: E402
from glucotwin.ingestion.csv_loader import CANONICAL_FIELDS, IngestionOptions  # noqa: E402
from glucotwin.ingestion.importer import commit_import, validate_csv_file  # noqa: E402

AUTO = "(detect automatically)"


def _source_bytes() -> tuple[bytes | None, str | None]:
    upload = st.file_uploader("CSV file", type=["csv"], key="dx_upload",
                              help="Columns: timestamp and glucose are required; patient_id and unit are optional.")
    if upload is not None:
        return upload.getvalue(), upload.name
    demo = sorted(DEMO_DATA_DIR.glob("cgm_messy_export_seed*.csv")) if DEMO_DATA_DIR.exists() else []
    if demo:
        if st.toggle(f"Use the demo messy export instead ({demo[0].name})", key="dx_demo"):
            return demo[0].read_bytes(), demo[0].name
    return None, None


def import_tab() -> None:
    data, name = _source_bytes()
    if data is None:
        st.info("Upload a CSV to validate it. Nothing is written until you confirm the import.")
        return
    try:
        header = list(pd.read_csv(io.BytesIO(data), nrows=0, dtype=str, encoding="utf-8-sig").columns)
    except Exception as exc:  # noqa: BLE001
        st.error(f"The file could not be read as CSV: {exc}")
        return
    ids = [r["patient_id"] for r in core.patients()]
    with st.expander("Import options and column mapping", expanded=False, icon=":material/tune:"):
        c1, c2, c3 = st.columns(3)
        source_name = c1.text_input("Source name", value="uploaded_csv", key="dx_source")
        default_pid = c2.selectbox("Patient for files without a patient_id column", ["(none)", *ids], key="dx_pid")
        unit = c3.selectbox("Glucose unit", ["(from file)", "mg/dL", "mmol/L"], key="dx_unit")
        st.caption("Column mapping (leave on automatic unless your headers are unusual)")
        cols = st.columns(len(CANONICAL_FIELDS))
        mapping = {}
        for col, field in zip(cols, CANONICAL_FIELDS):
            pick = col.selectbox(field, [AUTO, *header], key=f"dx_map_{field}")
            if pick != AUTO:
                mapping[field] = pick
    options = IngestionOptions(
        default_patient_id=None if default_pid == "(none)" else default_pid,
        column_mapping=mapping or None,
        unit_override=None if unit == "(from file)" else unit,
        source_name=source_name.strip() or "uploaded_csv",
        filename=name,
    )
    with st.spinner("Validating…"):
        try:
            result = validate_csv_file(core.db_path(), io.BytesIO(data), options)
        except GlucoTwinError as exc:
            st.error(f"File not accepted: {exc}")
            return

    c = st.columns(5)
    for col, (label, value) in zip(c, [
        ("Rows received", result.rows_received), ("Accepted", result.rows_accepted),
        ("Duplicates dropped", result.duplicate_rows_dropped), ("Rejected", result.rows_rejected),
        ("Out-of-order rows", result.out_of_order_rows),
    ]):
        with col:
            ui.card(label, f"{value:,}", "")
    balance = "balances" if result.accounting_balances() else "DOES NOT balance"
    st.caption(f"Accounting {balance}: received = accepted + duplicates + rejected. "
               f"SHA-256 {result.sha256[:16]}… · unit mode: {result.unit_mode}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Column mapping used**")
        st.dataframe(pd.DataFrame([{"GlucoTwin field": k, "File column": v} for k, v in result.column_map.items()]),
                     hide_index=True, width="stretch")
    with right:
        st.markdown("**Rejections by reason**")
        cats = result.rejected_by_category()
        if cats:
            st.dataframe(pd.DataFrame([{"Category": k, "Rows": v} for k, v in cats.items()]), hide_index=True, width="stretch")
        else:
            st.success("No rows rejected.")

    t1, t2, t3 = st.tabs(["Accepted preview", "Rejected rows", "Quality summary"])
    with t1:
        st.dataframe(result.preview(50).round({"glucose_mg_dl": 1}), hide_index=True, width="stretch")
    with t2:
        if result.rejected:
            st.dataframe(pd.DataFrame([{"Line": r.row_number, "Category": r.category, "Reason": r.reason,
                                        "Patient": r.patient_id, "Raw values": ", ".join(f"{k}={v}" for k, v in r.raw.items())}
                                       for r in result.rejected]), hide_index=True, width="stretch", height=320)
        else:
            st.info("No rejected rows.")
    with t3:
        if result.quality:
            st.dataframe(pd.DataFrame([{
                "Patient": q.patient_id, "Readings": q.observations, "First": ui.fmt_ts(q.first_timestamp),
                "Last": ui.fmt_ts(q.last_timestamp), "Coverage %": q.coverage_pct, "Gaps": len(q.gaps),
                "Longest gap (min)": q.longest_gap_min,
            } for q in result.quality]), hide_index=True, width="stretch")
        else:
            st.info("No accepted readings to summarise.")

    st.markdown("#### Confirm import")
    if result.rows_accepted == 0:
        st.warning("Nothing to import: no rows were accepted.")
        return
    licence = st.text_area("Licence / data-use note (required)", key="dx_licence",
                           placeholder="e.g. Synthetic file generated by GlucoTwin; or the dataset licence and its URL")
    sure = st.checkbox(f"Write {result.rows_accepted:,} accepted readings to the database. "
                       "Readings already stored for the same patient and time are skipped.", key="dx_sure")
    if st.button("Import accepted rows", type="primary", disabled=not (sure and licence.strip()), key="dx_go"):
        result.license_note = licence.strip()
        with st.spinner("Importing…"):
            try:
                summary = commit_import(core.db_path(), result)
            except GlucoTwinError as exc:
                st.error(f"Import failed; nothing was written: {exc}")
                return
        st.success(f"Import #{summary.import_id}: {summary.rows_inserted:,} new readings stored, "
                   f"{summary.rows_already_present:,} already present, {result.rows_rejected:,} rejected "
                   f"(patients: {', '.join(summary.patients)}).")


def browse_tab() -> None:
    row = ui.need_patient()
    if row is None:
        return
    pid = row["patient_id"]
    span = core.query(repository.observation_span, pid)
    if span["n"] == 0:
        st.info(f"{pid} has no stored readings.")
        return
    first, last = span["first"].date(), span["last"].date()
    default_start = max(first, last - timedelta(days=2))
    picked = st.date_input("Date range (UTC)", value=(default_start, last), min_value=first, max_value=last, key=f"dx_range_{pid}")
    if not isinstance(picked, tuple) or len(picked) != 2:
        st.info("Choose an end date.")
        return
    start = datetime.combine(picked[0], time.min)
    end = datetime.combine(picked[1], time.min) + timedelta(days=1)
    frame = core.query(repository.get_observations, pid, start=start, end=end)
    st.caption(f"{len(frame):,} readings between {picked[0]} and {picked[1]} (of {span['n']:,} stored).")
    if frame.empty:
        st.info("No readings in this range.")
        return
    st.plotly_chart(charts.observations_chart(frame, EVENT_THRESHOLD_MG_DL), width="stretch", config={"displayModeBar": False})
    st.dataframe(frame, hide_index=True, width="stretch", height=300)
    st.download_button("Download these rows (CSV)", frame.to_csv(index=False).encode("utf-8"),
                       file_name=f"{pid}_{picked[0]}_{picked[1]}.csv", mime="text/csv")


def history_tab() -> None:
    imports = core.query(repository.list_dataset_imports)
    if not imports:
        st.info("No imports recorded.")
        return
    st.dataframe(pd.DataFrame(imports).rename(columns=str), hide_index=True, width="stretch")


def render() -> None:
    if not ui.setup("Data Explorer", "Validate CSV files before import, and browse stored CGM readings.", eyebrow="Data"):
        return
    t1, t2, t3 = st.tabs(["Import CSV", "Browse observations", "Import history"])
    with t1:
        import_tab()
    with t2:
        browse_tab()
    with t3:
        history_tab()
    ui.footer()


render()
