"""GlucoTwin Streamlit entry point: `streamlit run app/Home.py`.

Defines the page navigation. Each page lives in app/views/ and renders the shared
sidebar itself, so pages also work (and are tested) on their own.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

VIEWS = Path(__file__).resolve().parent / "views"

st.set_page_config(page_title="GlucoTwin", page_icon=":material/monitor_heart:", layout="wide",
                   initial_sidebar_state="expanded")

pages = {
    "Monitor": [
        st.Page(VIEWS / "overview.py", title="Overview", icon=":material/dashboard:", default=True),
        st.Page(VIEWS / "twin.py", title="Patient Digital Twin", icon=":material/monitor_heart:"),
        st.Page(VIEWS / "forecasting.py", title="Glucose Forecasting", icon=":material/timeline:"),
        st.Page(VIEWS / "whatif.py", title="What-If Simulator", icon=":material/science:"),
    ],
    "Data": [
        st.Page(VIEWS / "registry.py", title="Patient Registry", icon=":material/badge:"),
        st.Page(VIEWS / "explorer.py", title="Data Explorer", icon=":material/table_view:"),
    ],
    "Model": [
        st.Page(VIEWS / "evaluation.py", title="Model Evaluation", icon=":material/analytics:"),
        st.Page(VIEWS / "about.py", title="About & Provenance", icon=":material/info:"),
    ],
}
st.navigation(pages, position="sidebar").run()
