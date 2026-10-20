"""Central, project-defined configuration for GlucoTwin.

Values described as plausibility bounds are data-validation limits, not clinical
thresholds. Research settings are documented where they are used.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DEFAULT_DB_PATH: Path = DATA_DIR / "glucotwin.sqlite"
DEMO_DATA_DIR: Path = DATA_DIR / "demo"

MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_ARTIFACT_NAME: str = "glucose_forecaster"

SCHEMA_VERSION: int = 2

# CGM sampling
CGM_SAMPLE_INTERVAL_MIN: int = 5
# A gap is any interval longer than GAP_FACTOR * CGM_SAMPLE_INTERVAL_MIN.
GAP_FACTOR: float = 1.5

# Unit conversion: molar mass of glucose (g/mol) divided by 10 (mg/dL per mmol/L).
MG_DL_PER_MMOL_L: float = 18.0182

# Plausibility bounds for CGM glucose values (data validation, not clinical thresholds).
GLUCOSE_MIN_MG_DL: float = 20.0
GLUCOSE_MAX_MG_DL: float = 600.0

# Ingestion limits
MAX_IMPORT_BYTES: int = 50 * 1024 * 1024
FUTURE_TOLERANCE_MIN: int = 5

# --- Forecasting task (Stage A) -------------------------------------------------
# Input window and forecast horizon for the research task.
INPUT_WINDOW_MIN: int = 60
FORECAST_HORIZON_MIN: int = 120
# A window needs at least this many readings out of the 13 possible 5-minute slots
# in [cutoff - 60 min, cutoff]. Windows with fewer readings are skipped, not imputed.
MIN_READINGS_IN_WINDOW: int = 9
# The 120-minute target is the reading whose timestamp is within this many minutes
# of cutoff + horizon. If no such reading exists, the window has no target.
TARGET_TOLERANCE_MIN: float = 2.5
# The threshold event is labelled only if the future window is at least this complete.
MIN_FUTURE_COVERAGE: float = 0.8
# EXPERIMENTAL threshold for the "any reading above X in the next 120 minutes" label.
# It is a research labelling choice, not a clinical alert threshold.
EVENT_THRESHOLD_MG_DL: float = 180.0

# --- Digital twin (Stage B) -----------------------------------------------------
# A stream is stale when the newest accepted reading is older than this, relative
# to the twin clock. A stale twin does not produce or display a current forecast.
STALE_AFTER_MIN: int = 15
# Number of minutes of history kept in the twin state for display.
TWIN_HISTORY_MIN: int = 360
