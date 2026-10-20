# GlucoTwin

An AI-powered **digital twin research prototype** that forecasts glucose two hours ahead
for people with Type 2 diabetes, built entirely on locally generated synthetic data.

> **Disclaimer.** GlucoTwin is a research prototype. It is not a medical device, it has not
> been clinically validated, and it must not be used for diagnosis, treatment, or insulin or
> medication decisions. Forecasts are statistical patterns in (mostly synthetic) data and do not
> imply causation.

## What it does

* **Validated data pipeline** (Stages 1–2): SQLite schema with migrations, Pydantic models,
  synthetic EHR and CGM generators, and CSV ingestion that gives every rejected row a reason.
* **Forecasting** (Stage A): from a 60-minute window of 5-minute CGM readings, predicts the
  value 120 minutes ahead (scikit-learn `HistGradientBoostingRegressor`). It also gives a calibrated
  probability that any reading in the next 120 minutes exceeds an experimental 180 mg/dL threshold.
  Evaluation uses held-out patients, a time-based check, and two baselines.
* **Digital twin** (Stage B): per-patient state, incremental ingestion with explicit
  duplicate / out-of-order / stale / missing-data handling, stored forecasts with model version
  and input cutoff, and a deterministic replay simulator.
* **App** (Stage C): an 8-page Streamlit + Plotly interface: Overview, Patient Registry,
  Patient Digital Twin, Glucose Forecasting, Data Explorer, Model Evaluation, What-If Simulator,
  About & Provenance.

Everything runs offline on a laptop: no GPU, Docker, cloud or paid APIs.

## Run it in VS Code (easiest)

1. Install **Python 3.12** from <https://www.python.org/downloads/> (3.11, 3.13 and 3.14 also work).
   On Windows, tick **"Add python.exe to PATH"** in the installer.
2. Unzip `glucotwin.zip` and open the `glucotwin` folder in VS Code (**File → Open Folder…**).
   Install the recommended **Python** extension if VS Code asks.
3. Open a terminal (**Terminal → New Terminal**) and run:

   | Windows | macOS / Linux |
   |---|---|
   | `.\setup_and_run.bat` | `bash setup_and_run.sh` |

The script creates `.venv`, installs the packages (a few minutes the first time), prints a terminal
demo of the twin's forecasts, then starts the app and opens <http://localhost:8501> in your browser.
Press **Ctrl+C** in the terminal to stop it. Run the same script again next time; it skips steps that
are already done. On Windows you can also double-click `setup_and_run.bat`.

The zip already contains the demo database (`data/`) and a trained model (`models/`), so nothing has
to be built. Delete those folders to regenerate them; the script rebuilds anything that is missing.

**After the first setup**, choose the `.venv` interpreter (**Ctrl+Shift+P → Python: Select Interpreter**,
pick the one in `.venv`). Then use **Run and Debug** (Ctrl+Shift+D), pick an entry and press **F5**:

* *1. GlucoTwin app (Streamlit)*
* *2. Terminal demo (twin replay)*: prints forecasts next to the readings that actually arrived
* *3. Train model*: retrains and prints held-out metrics
* *4. Rebuild demo database (--reset)*
* *5. Run all tests*

The Testing panel (flask icon) also discovers the pytest suite.

## Manual setup (any terminal)

Run all commands from the `glucotwin` project folder.

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python scripts/build_demo_db.py --reset
python scripts/train_model.py
python scripts/demo_twin.py
streamlit run app/Home.py
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
python scripts/build_demo_db.py --reset
python scripts/train_model.py
python scripts/demo_twin.py
streamlit run app/Home.py
```

If PowerShell refuses to run the activation script, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, in the same window.
`--reset` is needed only because the zip already includes a database.

> Verified on Linux from a fresh copy: the macOS/Linux sequence and `setup_and_run.sh`, and the test
> suite on Python 3.11, 3.12, 3.13 and 3.14. All pinned packages have prebuilt wheels for Windows and
> macOS on these versions, but the PowerShell lines and `setup_and_run.bat` could not be run on a
> Windows machine for this build.

`build_demo_db.py` creates `data/glucotwin.sqlite` with 24 synthetic patients × 14 days
(96,768 readings, about 20 s). Add `--reset` to rebuild an existing database; `--patients`,
`--days` and `--seed` change the cohort.

## View the app

```bash
streamlit run app/Home.py
```

Then open <http://localhost:8501>. Good first steps:

1. **Patient Digital Twin**: press **Play** (or **+1 hour**) to replay a patient's readings
   through the twin. The cyan dotted line is the forecast; the shaded area is time the twin
   has not observed yet.
2. **Glucose Forecasting**: after a few hours of replay, compare past forecasts with the
   readings that actually arrived.
3. **What-If Simulator**: edit the model's real inputs and see the hypothetical forecast.
4. **Data Explorer**: upload a CSV, or toggle the demo *messy export*, to see validation at work.

## Train the model

```bash
python scripts/train_model.py
```

This trains on the demo database and writes `models/glucose_forecaster.joblib`, a JSON sidecar
(`models/glucose_forecaster.json`: feature schema, config, dataset description, metrics,
timestamp, library versions), and one row per split/task/method to the `model_evaluations` table.
Options: `--db`, `--models-dir`, `--seed`, `--test-fraction`.

### Results from the verified build (synthetic data only)

Default cohort (24 patients, seed 20260630); 7 held-out patients; 28,000 held-out windows.

| 120-min forecast | Held-out patients MAE / RMSE (mg/dL) | Temporal check MAE / RMSE |
|---|---|---|
| Model (HistGB) | **10.18 / 13.64** | **9.65 / 13.01** |
| Persistence | 20.68 / 26.62 | 22.49 / 28.30 |
| Linear trend | 35.83 / 51.79 | 38.92 / 55.65 |

Event "any reading > 180 mg/dL in the next 120 min", held-out patients (n = 28,028; 10,513 positive):
model precision 0.939, recall 0.916, F1 0.927, PR-AUC 0.985. The persistence rule scores F1 0.867.

**Read these numbers with care.** The synthetic generator places meals at nearly fixed times,
and the model's most important features are time of day. That is why it beats persistence here;
real data would be much harder. With only **6** patients (the old default), the model did **not**
beat persistence on held-out patients (MAE 31.9 vs 20.8 mg/dL), because it memorised four
training patients' glucose levels. This is why the default is now 24.

## Run the tests

```bash
python -m pytest
```

221 tests (220 + 1 skipped on Python 3.11, where SHAP is not installed): the original 141 Stage 1–2
tests (two assertions updated from schema version 1 to 2),
plus ML leakage/split/baseline/persistence tests, twin engine tests (duplicates, out-of-order,
staleness, determinism, concurrency, migration) and Streamlit `AppTest` smoke tests that render
every page with data, without a database, and without a model. They take about a minute.

## Project layout

```
glucotwin/            core package
  db.py               schema + migrations (v1 Stages 1-2, v2 twin/ML tables)
  repository.py       parameterised persistence helpers
  ingestion/          CSV validation and import
  synthetic/          cohort, EHR, CGM and single-patient generators
  ml/                 features, dataset/splits/baselines, metrics, training, artifacts
  twin/               TwinService and ReplaySession
  limitations.py      disclaimer and limitations shown in the app
app/                  Streamlit app (Home.py + views/)
scripts/              build_demo_db.py, train_model.py, demo_twin.py
.vscode/              run/debug entries, tasks, settings
tests/                pytest suite
docs/                 architecture.md, data_ingestion.md, screenshots/
```

See [docs/architecture.md](docs/architecture.md) for diagrams and
[docs/data_ingestion.md](docs/data_ingestion.md) for the CSV format.

## Configuration

No configuration is needed. `.streamlit/config.toml` sets the theme and opens your browser
automatically. The app optionally reads `GLUCOTWIN_DB_PATH` and
`GLUCOTWIN_MODELS_DIR` from the environment (see `.env.example`); the tests use them to point the
app at temporary files.

## Limitations

* The demo data is fully synthetic and much more regular than real CGM data.
* Inputs are CGM only. Meals, insulin and other medication, activity and sleep are not modelled.
* The 180 mg/dL threshold is an experimental labelling choice, not a clinical alert level.
* The forecast band is the empirical 10th–90th percentile of held-out errors, not a calibrated
  per-prediction interval. SHAP values explain the model's arithmetic, not physiology.
* Timestamps are treated as UTC. The app is single-user, with no authentication, and is not designed
  for identifiable patient data.

The full list is on the app's **About & Provenance** page (`glucotwin/limitations.py`).

## Licence

MIT; see [LICENSE](LICENSE). All bundled data is generated locally by this code.
