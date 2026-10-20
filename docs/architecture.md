# GlucoTwin architecture

GlucoTwin is a local, single-user research prototype. Everything runs on one machine:
a SQLite file, a scikit-learn model saved with joblib, and a Streamlit app. There are no
network calls at runtime, no GPU, and no paid services.

> Not a medical device. See the disclaimer in the README.

## Components

```mermaid
flowchart LR
    subgraph Sources
        GEN["Synthetic generators<br/>glucotwin.synthetic"]
        CSV["User CSV files"]
    end
    subgraph Ingestion["Validated ingestion (Stages 1–2)"]
        VAL["csv_loader.ingest_csv<br/>per-row rejection reasons"]
        COMMIT["importer.commit_import<br/>atomic, audited"]
    end
    DB[("SQLite<br/>schema v2")]
    subgraph ML["Stage A · ML pipeline"]
        FEAT["features.py<br/>past-only window features"]
        DS["dataset.py<br/>windows · labels · splits · baselines"]
        TRAIN["train.py<br/>HistGB regressor + calibrated classifier"]
        ART["models/glucose_forecaster.joblib<br/>+ JSON sidecar"]
    end
    subgraph Twin["Stage B · Digital twin"]
        SVC["TwinService<br/>ingest · dedupe · stale · forecast"]
        REP["ReplaySession<br/>deterministic simulated clock"]
    end
    APP["Stage C · Streamlit app<br/>8 pages"]

    GEN --> VAL
    CSV --> VAL
    VAL --> COMMIT --> DB
    DB --> DS
    FEAT --> DS --> TRAIN --> ART
    TRAIN -- model_evaluations --> DB
    ART --> SVC
    FEAT --> SVC
    REP --> SVC
    SVC -- predictions · twin_states --> DB
    DB --> APP
    ART --> APP
    REP --> APP
```

## Database (schema v2)

Version 1 (Stages 1–2) is unchanged. Migration 2 is purely additive: it creates four
tables and touches no existing rows. `init_db` applies migrations in order, each in its
own transaction, and refuses a database newer than the code.

```mermaid
erDiagram
    patients ||--o{ clinical_records : has
    patients ||--o{ sensor_observations : has
    patients ||--o| patient_provenance : "v2"
    patients ||--o{ predictions : "v2"
    patients ||--o| twin_states : "v2"
    twin_states }o--o| predictions : latest_prediction_id
    model_evaluations }o..o{ predictions : "same model_version"

    patients { text patient_id PK  text synthetic_status }
    sensor_observations { text patient_id FK  text timestamp  real glucose_value }
    dataset_imports { text sha256  text license_note }
    patient_provenance { text generator  int seed  text created_via }
    model_evaluations { text model_version  text evaluation_split  text task  text method  int n_samples  int n_patients  text metrics_json }
    predictions { text model_version  text input_cutoff  text target_time  real predicted_glucose  real persistence_glucose  real event_probability }
    twin_states { text twin_clock  text head_timestamp  text freshness  text state_json }
```

## Forecasting task and leakage control

```mermaid
flowchart LR
    W["Input window<br/>(cutoff − 60 min, cutoff]<br/>features only"] --> C(("cutoff =<br/>newest reading"))
    C --> H["Label horizon<br/>(cutoff, cutoff + 120 min]<br/>target + event label only"]
```

* Features: latest value, lags at 5/10/15/30/45/60 min, 60-min and 15-min slope, mean, std,
  min, max, readings in window, longest gap, minutes since last reading, time of day (sin/cos).
  `features_at_index` slices the arrays at the cutoff before computing anything.
* Windows with fewer than 9 of 13 readings are skipped. Lags with no reading are NaN, never imputed.
* Target: the reading within ±2.5 min of cutoff + 120 min, modelled as the change from the latest
  reading. Event label: any reading > 180 mg/dL (experimental) in the horizon, only if ≥ 80 % of the
  horizon's readings exist.

### Splits

```mermaid
flowchart TB
    ALL["All patients"] -->|"seeded shuffle"| TR["Training patients (70 %)"]
    ALL --> TE["Held-out patients (30 %)<br/>primary evaluation"]
    TR --> FIT["Windows whose label horizon ends ≤ 80 % split time<br/>→ model fit"]
    TR --> PURGE["Windows straddling the split<br/>→ dropped"]
    TR --> TC["Windows whose input starts ≥ split time<br/>→ temporal check"]
    FIT --> CLS["Event classifier: fit patients / calibration patients<br/>(patient-disjoint subsets of training patients)"]
```

Preprocessing that is learned (the histogram bin edges inside HistGradientBoosting and the
sigmoid calibration) is fitted on training patients only. Early stopping is disabled because
its random validation split would mix overlapping windows of the same patient.

## Twin engine

```mermaid
stateDiagram-v2
    [*] --> no_data
    no_data --> fresh: accepted reading
    fresh --> fresh: reading at head (forecast if ≥ 9 readings in window)
    fresh --> stale: twin clock − head > 15 min
    stale --> fresh: new reading at head
    note right of stale: no current forecast shown,\nno extrapolation
```

Ingest policy for each incoming reading:

| Case | Result |
|------|--------|
| Fails validation (range, non-finite, future) | `invalid`, not stored |
| Same timestamp, same value, at/behind head | `duplicate`, ignored |
| Same timestamp, same value, ahead of head (replay of stored data) | `already_stored`, head advances |
| Same timestamp, different value | `conflict`, rejected, stored value kept |
| New timestamp at/behind head | `out_of_order`, stored as late reading, no forecast, history not rewritten |
| New timestamp ahead of head | `accepted`, head advances, forecast attempted |

Twin updates are read-modify-write, so each one runs in a `BEGIN IMMEDIATE` transaction.
A regression test feeds readings from four threads and checks no update is lost.

The replay advances a simulated clock in 5-minute steps and feeds the stored readings that are
due. The clock, not the wall clock, is used for freshness and `created_at`, so a replay is fully
deterministic. In the app there is one replay per patient per server process, shared by every
browser tab, with a lock around each step.

## App

`app/Home.py` defines the navigation. Each page lives in `app/views/` and calls `ui.setup()`,
which renders the shared sidebar and returns early with instructions when no database exists.
The selected patient is kept in `st.session_state`. The live replay uses `st.fragment(run_every=1s)`
so only the replay panel reruns while playing.
