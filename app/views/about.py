"""About & Provenance: disclaimer, data sources and licences, synthetic-data assumptions, versions, limitations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import platform  # noqa: E402
from importlib.metadata import PackageNotFoundError, version  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import core, ui  # noqa: E402
from glucotwin import __version__, repository  # noqa: E402
from glucotwin.config import SCHEMA_VERSION  # noqa: E402
from glucotwin.db import schema_version  # noqa: E402
from glucotwin.limitations import DISCLAIMER, LIMITATIONS  # noqa: E402
from glucotwin.synthetic.cohort import COHORT_ASSUMPTIONS  # noqa: E402

PACKAGES = ("streamlit", "plotly", "pandas", "numpy", "scikit-learn", "joblib", "pydantic", "shap")


def _v(pkg: str) -> str:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "not installed"


def render() -> None:
    # The disclaimer is shown even when no database exists, so render it before the readiness check.
    ui.inject_css()
    ui.sidebar()
    ui.header("About & Provenance", "What GlucoTwin is, where its data comes from, and what it cannot do.", eyebrow="About")
    st.error(DISCLAIMER, icon=":material/gpp_maybe:")

    st.markdown("#### Data sources and licences")
    ready, message = core.db_ready()
    if ready:
        imports = core.query(repository.list_dataset_imports)
        if imports:
            st.dataframe(pd.DataFrame([{
                "Import": i["id"], "Source": i["source_name"], "File": i["filename"], "Licence / data-use note": i["license_note"],
                "Rows stored": i["rows_stored"], "Already present": i["rows_already_present"], "Rejected": i["rows_rejected"],
                "Imported (UTC)": i["imported_at"].replace("T", " "), "SHA-256": i["sha256"][:12] + "…",
            } for i in imports]), hide_index=True, width="stretch")
        else:
            st.info("No datasets have been imported yet.")
        rows = core.patients()
        counts = pd.Series([r["synthetic_status"] for r in rows]).value_counts().to_dict() if rows else {}
        st.caption(f"Patients by data status: {counts or 'none'}")
    else:
        st.info(message)
    st.markdown(
        "- **Synthetic EHR and CGM** — generated locally by `glucotwin.synthetic` (this project, MIT licence). "
        "No real person's data is included.\n"
        "- **ADAG relation** used to link synthetic HbA1c to CGM mean: Nathan DM et al., *Diabetes Care* 2008;31:1473–1478 "
        "(a published regression; only its two coefficients are used).\n"
        "- **User-imported CSV files** — recorded above with the licence note entered at import time."
    )

    st.markdown("#### Synthetic-data assumptions")
    for item in COHORT_ASSUMPTIONS:
        st.markdown(f"- {item}")

    st.markdown("#### Versions")
    side = core.sidecar()
    db_v = schema_version(core.db_path()) if ready else None
    ui.kv([
        ("GlucoTwin", __version__),
        ("Python", platform.python_version()),
        ("Database schema", f"v{db_v} (code expects v{SCHEMA_VERSION})" if db_v else "no database"),
        ("Model", f"{side['model_version']} · trained {side['trained_at_utc']} UTC" if side else "not trained"),
        *[(p, _v(p)) for p in PACKAGES],
    ])

    st.markdown("#### Limitations")
    for item in LIMITATIONS:
        st.markdown(f"- {item}")
    ui.footer()


render()
