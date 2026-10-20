"""Visual system and shared components: navy/indigo with cyan accents on light surfaces."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import streamlit as st

from app import core
from glucotwin.limitations import DISCLAIMER

NAVY = "#0B1736"
INDIGO = "#4338CA"
CYAN = "#0891B2"
RUST = "#C2410C"
MUTED = "#5B6787"
GRID = "#E3E8F3"
SURFACE = "#FFFFFF"

STATUS = {
    "fresh": ("#15803D", "#DCFCE7", "●", "Fresh"),
    "stale": ("#B45309", "#FEF3C7", "▲", "Stale"),
    "no_data": ("#475569", "#E2E8F0", "○", "No data"),
}

_CSS = f"""
<style>
:root {{ --gt-navy:{NAVY}; --gt-indigo:{INDIGO}; --gt-cyan:{CYAN}; --gt-muted:{MUTED}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3 {{ color: var(--gt-navy); letter-spacing: -0.01em; }}
.gt-header {{ display:flex; align-items:flex-end; justify-content:space-between; gap:1rem;
  border-bottom:1px solid #D7DEEC; padding-bottom:.9rem; margin-bottom:1.2rem; flex-wrap:wrap; }}
.gt-header h1 {{ font-size:1.75rem; font-weight:700; margin:0; padding:0; }}
.gt-header p {{ color:var(--gt-muted); margin:.25rem 0 0 0; font-size:.95rem; }}
.gt-eyebrow {{ color:var(--gt-cyan); font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }}
.gt-card {{ background:{SURFACE}; border:1px solid #D7DEEC; border-radius:14px; padding:14px 16px;
  box-shadow:0 1px 2px rgba(11,23,54,.04); height:100%; }}
.gt-card .gt-label {{ color:var(--gt-muted); font-size:.74rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }}
.gt-card .gt-value {{ color:var(--gt-navy); font-size:1.55rem; font-weight:700; line-height:1.25; margin-top:.2rem;
  font-variant-numeric: tabular-nums; }}
.gt-card .gt-value small {{ font-size:.8rem; font-weight:500; color:var(--gt-muted); margin-left:.2rem; }}
.gt-card .gt-sub {{ color:var(--gt-muted); font-size:.82rem; margin-top:.25rem; }}
.gt-card.gt-accent {{ border-top:3px solid var(--gt-cyan); }}
.gt-card.gt-indigo {{ border-top:3px solid var(--gt-indigo); }}
.gt-pill {{ display:inline-flex; align-items:center; gap:.35rem; border-radius:999px; padding:.12rem .6rem;
  font-size:.78rem; font-weight:600; }}
.gt-sim {{ display:flex; align-items:center; gap:.6rem; background:#FFF7E6; border:1px solid #F5C77E; color:#7A3E00;
  border-radius:12px; padding:.55rem .9rem; font-size:.86rem; margin-bottom:1rem; }}
.gt-sim b {{ letter-spacing:.12em; }}
.gt-hypo {{ background:#ECFEFF; border:1px dashed var(--gt-cyan); color:#0E4F5E; border-radius:12px; padding:.55rem .9rem;
  font-size:.86rem; margin:.5rem 0 1rem 0; }}
.gt-foot {{ color:var(--gt-muted); font-size:.78rem; border-top:1px solid #D7DEEC; margin-top:2.5rem; padding-top:.8rem; }}
.gt-side-meta {{ font-size:.75rem; color:#9FB0DA; line-height:1.5; }}
.gt-side-meta code {{ color:#BFEFFF; background:transparent; font-size:.72rem; }}
.gt-kv {{ display:grid; grid-template-columns:max-content 1fr; gap:.3rem 1rem; font-size:.9rem; }}
.gt-kv dt {{ color:var(--gt-muted); }} .gt-kv dd {{ margin:0; color:var(--gt-navy); font-weight:500; }}
.gt-nr {{ color:#94A3B8; font-style:italic; }}
</style>
"""

def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str, eyebrow: str = "GlucoTwin") -> None:
    st.markdown(
        f'<div class="gt-header"><div><div class="gt-eyebrow">{esc(eyebrow)}</div>'
        f"<h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div></div>",
        unsafe_allow_html=True,
    )


def card(label: str, value: str, sub: str = "", unit: str = "", tone: str = "") -> None:
    cls = {"cyan": " gt-accent", "indigo": " gt-indigo"}.get(tone, "")
    unit_html = f"<small>{esc(unit)}</small>" if unit else ""
    st.markdown(
        f'<div class="gt-card{cls}"><div class="gt-label">{esc(label)}</div>'
        f'<div class="gt-value">{esc(value)}{unit_html}</div><div class="gt-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def status_pill(freshness: str) -> str:
    fg, bg, icon, label = STATUS.get(freshness, STATUS["no_data"])
    return f'<span class="gt-pill" style="color:{fg};background:{bg}">{icon} {label}</span>'


def simulated_banner(row: dict[str, Any] | None, text: str | None = None) -> None:
    """Always-visible label for synthetic data. Pass `text` for non-patient contexts."""
    if text is None:
        if not core.is_synthetic(row):
            return
        text = (f"{row['patient_id']} is a fictional patient ({row['synthetic_status']}). "
                "Readings, records and forecasts are synthetic and are not clinical evidence.")
    st.markdown(f'<div class="gt-sim" role="status"><b>SIMULATED DATA</b><span>{esc(text)}</span></div>',
                unsafe_allow_html=True)


def hypothetical_note(text: str) -> None:
    st.markdown(f'<div class="gt-hypo"><b>HYPOTHETICAL.</b> {esc(text)}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(f'<div class="gt-foot">{esc(DISCLAIMER)}</div>', unsafe_allow_html=True)


def kv(items: list[tuple[str, Any]]) -> None:
    body = "".join(
        f"<dt>{esc(k)}</dt><dd>{v if isinstance(v, Raw) else esc(v)}</dd>" for k, v in items
    )
    st.markdown(f'<dl class="gt-kv">{body}</dl>', unsafe_allow_html=True)


class Raw(str):
    """Marks a string as already-escaped HTML for kv()."""


def not_recorded() -> Raw:
    return Raw('<span class="gt-nr">not recorded</span>')


def fmt_ts(value: datetime | None) -> str:
    return "—" if value is None else f"{value:%Y-%m-%d %H:%M}"


def fmt_age(minutes: float | None) -> str:
    """Human-readable age of a reading."""
    if minutes is None:
        return "—"
    if minutes < 120:
        return f"{minutes:.0f} min"
    if minutes < 48 * 60:
        return f"{minutes / 60:.1f} h"
    return f"{minutes / 1440:,.0f} days"


def fmt_num(value: float | None, digits: int = 0) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def sidebar() -> None:
    """Brand, patient selector and status. Called by every page so it also renders under AppTest."""
    assets = core.ROOT / "app" / "assets"
    st.logo(str(assets / "logo.svg"), size="large", icon_image=str(assets / "icon.svg"))
    with st.sidebar:
        st.markdown('<div class="gt-side-meta" style="margin-bottom:.6rem">Research prototype · not a medical device</div>',
                    unsafe_allow_html=True)
        ready, _ = core.db_ready()
        if not ready:
            st.caption("No database loaded.")
            return
        rows = core.patients()
        ids = [r["patient_id"] for r in rows]
        if not ids:
            st.caption("No patients registered.")
            core.set_selected_patient(None)
            return
        current = core.selected_patient()
        if current not in ids:
            current = ids[0]
            core.set_selected_patient(current)
        labels = {r["patient_id"]: f"{r['patient_id']} · {r['display_label']}" for r in rows}

        def _changed() -> None:
            core.set_selected_patient(st.session_state["_patient_select"])

        # Widget state is page-local in multipage apps; the durable selection lives in
        # "selected_patient" and is pushed into the widget before it is created.
        if st.session_state.get("_patient_select") != current:
            st.session_state["_patient_select"] = current
        st.selectbox(
            "Patient", ids, key="_patient_select",
            format_func=lambda pid: labels.get(pid, pid), on_change=_changed,
        )
        model, _ = core.forecaster()
        st.markdown(
            f'<div class="gt-side-meta">Model: <code>{esc(model.model_version) if model else "not trained"}</code>'
            f"<br>Patients: {len(ids)}</div>",
            unsafe_allow_html=True,
        )


def setup(title: str, subtitle: str, eyebrow: str = "GlucoTwin") -> bool:
    """Common page frame. Returns False (after rendering an empty state) if there is no database."""
    inject_css()
    sidebar()
    header(title, subtitle, eyebrow)
    ready, message = core.db_ready()
    if not ready:
        st.info(
            f"{message}\n\nBuild the synthetic demo database from the project folder, then reload:\n\n"
            f"```\n{core.BUILD_CMD}\n{core.TRAIN_CMD}\n```"
        )
        footer()
        return False
    return True


def need_patient() -> dict[str, Any] | None:
    pid = core.selected_patient()
    row = core.patient(pid) if pid else None
    if row is None:
        st.info("No patient selected. Create or import a patient in **Patient Registry**.")
    return row
