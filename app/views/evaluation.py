"""Model Evaluation: stored metrics, baseline comparison, confusion matrices, dataset and limitations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app import charts, core, ui  # noqa: E402
from glucotwin import repository  # noqa: E402
from glucotwin.limitations import LIMITATIONS  # noqa: E402

SPLITS = {"patient_holdout": "Held-out patients", "temporal_check": "Temporal check (later 20% of training patients)"}
METHODS = {"model": "Model (HistGB)", "persistence": "Persistence", "linear_trend": "Linear trend",
           "persistence_rule": "Persistence rule (latest > threshold)", "trend_rule": "Trend rule (path crosses threshold)"}


def _f(v, d=3):
    return None if v is None else round(v, d)


def render() -> None:
    if not ui.setup("Model Evaluation", "Metrics computed on held-out data when the model was trained. Nothing here is hard-coded.",
                    eyebrow="Model"):
        return
    version = core.query(repository.latest_model_version)
    side = core.sidecar()
    if version is None:
        st.info("No model has been trained and evaluated on this database yet. From the project folder run:\n\n"
                f"```\n{core.TRAIN_CMD}\n```\n\nthen reload this page.")
        ui.footer()
        return
    if side is None or side.get("model_version") != version:
        st.warning(f"The newest evaluation in the database is for {version}, but the model file on disk "
                   f"is {side.get('model_version') if side else 'missing'}. Retrain with `{core.TRAIN_CMD}` to bring them in line.")
    rows = core.query(repository.list_model_evaluations, version)
    st.markdown(f"**Model** `{version}` · evaluated {rows[0]['evaluated_at'].replace('T', ' ')} UTC")
    if side and side["dataset_description"].get("all_data_synthetic"):
        ui.simulated_banner(None, "Every patient in the evaluation data is synthetic. These metrics describe the "
                                  "generator's data, not clinical accuracy.")

    reg = [r for r in rows if r["task"] == "regression_120min"]
    st.markdown("#### 120-minute glucose forecast")
    st.dataframe(pd.DataFrame([{
        "Split": SPLITS[r["evaluation_split"]], "Method": METHODS[r["method"]],
        "MAE (mg/dL)": _f(r["metrics"]["mae"], 2), "RMSE (mg/dL)": _f(r["metrics"]["rmse"], 2),
        "Bias (mg/dL)": _f(r["metrics"]["bias"], 2), "Windows (n)": r["n_samples"], "Patients": r["n_patients"],
    } for r in reg]), hide_index=True, width="stretch")
    bars = [{"split": r["evaluation_split"], "method": r["method"], "mae": r["metrics"]["mae"], "rmse": r["metrics"]["rmse"],
             "n_samples": r["n_samples"], "n_patients": r["n_patients"]} for r in reg]
    metric = st.segmented_control("Metric", ["mae", "rmse"], default="mae", format_func=str.upper, key="ev_metric") or "mae"
    st.plotly_chart(charts.baseline_bars(bars, metric), width="stretch", config={"displayModeBar": False})
    by = {(r["evaluation_split"], r["method"]): r["metrics"] for r in reg}
    for split, label in SPLITS.items():
        if (split, "model") not in by:
            continue
        m = by[(split, "model")]["mae"]
        for base in ("persistence", "linear_trend"):
            b = by[(split, base)]["mae"]
            word = "beats" if m < b else "does **not** beat"
            st.markdown(f"- {label}: the model {word} {METHODS[base].lower()} "
                        f"(MAE {m:.2f} vs {b:.2f} mg/dL, {(m - b) / b * 100:+.1f}%).")
    holdout = by.get(("patient_holdout", "model"))
    if holdout:
        with st.expander("Per-patient MAE on held-out patients"):
            st.dataframe(pd.DataFrame([{"Patient": k, "Model MAE": round(v["mae"], 2), "Windows": v["n"],
                                        "Persistence MAE": round(by[("patient_holdout", "persistence")]["per_patient_mae"][k]["mae"], 2)}
                                       for k, v in holdout["per_patient_mae"].items()]), hide_index=True, width="stretch")

    st.markdown("#### Threshold event: any reading above the experimental threshold in the next 120 minutes")
    status = side.get("classifier_status", {}) if side else {}
    if not status.get("trained"):
        st.info(f"The event classifier was not trained: {status.get('reason', 'unknown reason')}. "
                "Only the rule-based baselines below were evaluated.")
    else:
        st.caption(f"Calibration: {status.get('calibration_method')}. Decision threshold 0.5.")
    ev = [r for r in rows if r["task"] == "event_120min"]
    if ev:
        st.dataframe(pd.DataFrame([{
            "Split": SPLITS[r["evaluation_split"]], "Method": METHODS.get(r["method"], r["method"]),
            "Precision": _f(r["metrics"]["precision"]), "Recall": _f(r["metrics"]["recall"]), "F1": _f(r["metrics"]["f1"]),
            "PR-AUC": _f(r["metrics"]["pr_auc"]), "Brier": _f(r["metrics"]["brier"]),
            "Positives": r["metrics"]["n_positive"], "Windows (n)": r["n_samples"], "Patients": r["n_patients"],
        } for r in ev]), hide_index=True, width="stretch")
        st.caption("PR-AUC and Brier score need a probability, so they are blank for the yes/no rules.")
        split = st.radio("Confusion matrices for", list(SPLITS), format_func=SPLITS.get, horizontal=True, key="ev_cm_split")
        evs = [r for r in ev if r["evaluation_split"] == split]
        cols = st.columns(len(evs))
        for col, r in zip(cols, evs):
            with col:
                st.plotly_chart(charts.confusion(r["metrics"]["confusion_matrix"], METHODS.get(r["method"], r["method"])),
                                width="stretch", config={"displayModeBar": False}, key=f"cm_{split}_{r['method']}")

    if side:
        st.markdown("#### Feature importance (held-out patients)")
        perm = side["permutation_importance"]
        splits_used = side.get("regressor_split_counts", {})
        order = sorted(perm, key=lambda k: perm[k]["mean"], reverse=True)
        st.plotly_chart(charts.horizontal_bars(order, [perm[k]["mean"] for k in order],
                                               x_title="MAE increase when shuffled (mg/dL)", signed=False,
                                               errors=[perm[k]["std"] for k in order]),
                        width="stretch", config={"displayModeBar": False})
        unused = [k for k, v in splits_used.items() if v == 0]
        st.caption(f"Permutation importance on {side.get('permutation_importance_rows', 0):,} held-out windows. "
                   + (f"Never used by any tree split: {', '.join(unused)}." if unused else "Every feature is used by at least one split."))

        st.markdown("#### Dataset")
        d = side["dataset_description"]
        ui.kv([
            ("Patients", f"{d['patients_with_cgm']} with CGM ({d['synthetic_status_counts']})"),
            ("All synthetic", "yes" if d["all_data_synthetic"] else "no"),
            ("Generator seeds", ", ".join(map(str, d["generator_seeds"])) or "not recorded"),
            ("Readings", f"{d['observations_total']:,} · {d['observation_range'][0]} → {d['observation_range'][1]}"),
            ("Train patients", ", ".join(d["train_patients"])),
            ("Held-out patients", ", ".join(d["test_patients"])),
            ("Windows with a target", ", ".join(f"{SPLITS.get(k, k)}: {v:,}" for k, v in d["windows_with_regression_target"].items())),
        ])
        task = side["training_config"]["task"]
        st.caption(f"Task: {task['input_window_min']}-min input window → value at +{task['horizon_min']} min. "
                   f"Event threshold {task['event_threshold_mg_dl']:.0f} mg/dL — {task['event_threshold_note']}")
        with st.expander("Training configuration (JSON sidecar)"):
            st.json(side["training_config"], expanded=False)

    st.markdown("#### Limitations")
    for item in LIMITATIONS:
        st.markdown(f"- {item}")
    ui.footer()


render()
