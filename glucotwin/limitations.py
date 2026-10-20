"""Disclaimer and limitations, shared by the app, the README and the evaluation page."""

from __future__ import annotations

DISCLAIMER: str = (
    "GlucoTwin is a research prototype. It is not a medical device, it has not been clinically "
    "validated, and it must not be used for diagnosis, treatment, or insulin or medication decisions. "
    "Forecasts are statistical patterns in (mostly synthetic) data and do not imply causation."
)

LIMITATIONS: tuple[str, ...] = (
    "The demo cohort is fully synthetic. Its CGM traces come from a simplified generator (circadian rhythm, "
    "three meals a day at nearly fixed times, autoregressive noise); they do not reproduce real Type 2 "
    "diabetes physiology.",
    "Because synthetic meals happen at nearly the same time every day, the model leans heavily on time of day. "
    "Real meal timing varies, so this advantage would not carry over to real patients.",
    "Model metrics are computed on held-out synthetic patients only. They are not evidence of clinical accuracy. "
    "With the default 6-patient cohort the model did not beat persistence; the 24-patient default is used for that reason.",
    "The 180 mg/dL event threshold is an experimental labelling choice, not a clinical alert level.",
    "Inputs are CGM glucose only. Meals, carbohydrates, insulin, other medication, activity, sleep and stress are "
    "not model inputs, so their effects cannot be forecast or simulated.",
    "The shaded error band is the 10th-90th percentile of residuals on held-out synthetic patients. It is not a "
    "calibrated per-prediction interval.",
    "Feature contributions (SHAP) explain the model's arithmetic, not physiology. They do not indicate causes.",
    "What-if scenarios change model inputs only. Their outputs are hypothetical and are not physiological predictions.",
    "Timestamps are treated as UTC; naive timestamps in imported files are assumed to be UTC.",
    "Missing readings are never imputed: windows with fewer than 9 of 13 readings get no forecast, and a stale "
    "stream (no reading for 15 minutes on the twin clock) shows no current forecast.",
    "Overlapping windows from one patient are highly correlated, so the number of windows overstates the effective "
    "sample size; the number of patients is the more honest count.",
    "The app is a single-user local tool with no authentication and is not designed for identifiable patient data.",
)
