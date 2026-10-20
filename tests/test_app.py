"""Streamlit app: imports, smoke renders of every page, empty states and key interactions."""

import importlib.util
import py_compile
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
VIEWS = sorted((ROOT / "app" / "views").glob("*.py"))
PAGES = [ROOT / "app" / "Home.py", *VIEWS]
TIMEOUT = 60


def run(page: Path) -> AppTest:
    at = AppTest.from_file(str(page), default_timeout=TIMEOUT)
    at.run()
    return at


def text_of(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [i.value for i in at.info] + [w.value for w in at.warning]
    parts += [c.value for c in at.caption] + [e.value for e in at.error] + [s.value for s in at.success]
    return "\n".join(str(p) for p in parts)


@pytest.fixture
def app_env(trained_copy, monkeypatch):
    monkeypatch.setenv("GLUCOTWIN_DB_PATH", str(trained_copy["db"]))
    monkeypatch.setenv("GLUCOTWIN_MODELS_DIR", str(trained_copy["models"]))
    return trained_copy


def test_eight_pages_exist_and_compile():
    assert {p.stem for p in VIEWS} == {"overview", "registry", "twin", "forecasting", "explorer", "evaluation",
                                       "whatif", "about"}
    for page in PAGES:
        py_compile.compile(str(page), doraise=True)
    for module in ("core", "ui", "charts"):
        spec = importlib.util.spec_from_file_location(f"app.{module}", ROOT / "app" / f"{module}.py")
        assert spec is not None


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_page_renders_with_data(app_env, page):
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_page_handles_a_missing_database(tmp_path, monkeypatch, page):
    monkeypatch.setenv("GLUCOTWIN_DB_PATH", str(tmp_path / "missing.sqlite"))
    monkeypatch.setenv("GLUCOTWIN_MODELS_DIR", str(tmp_path / "no_models"))
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]
    if page.stem not in ("Home",):
        assert "build_demo_db.py" in text_of(at) or "No database" in text_of(at)
    assert not (tmp_path / "missing.sqlite").exists()  # pages never create a database silently


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_page_handles_no_trained_model(trained_copy, tmp_path, monkeypatch, page):
    import sqlite3
    conn = sqlite3.connect(trained_copy["db"])
    conn.execute("DELETE FROM model_evaluations")
    conn.commit()
    conn.close()
    monkeypatch.setenv("GLUCOTWIN_DB_PATH", str(trained_copy["db"]))
    monkeypatch.setenv("GLUCOTWIN_MODELS_DIR", str(tmp_path / "no_models"))
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]
    if page.stem in ("evaluation", "whatif"):
        assert "train_model.py" in text_of(at)


def test_empty_database_shows_empty_states(db_path, tmp_path, monkeypatch):
    monkeypatch.setenv("GLUCOTWIN_DB_PATH", str(db_path))
    monkeypatch.setenv("GLUCOTWIN_MODELS_DIR", str(tmp_path / "no_models"))
    for page in PAGES:
        at = run(page)
        assert not at.exception, (page.stem, [e.value for e in at.exception])


def test_twin_page_steps_and_labels_simulated_data(app_env):
    at = run(ROOT / "app" / "views" / "twin.py")
    assert "SIMULATED DATA" in text_of(at)
    at.button(key="tw_hour").click().run()
    assert not at.exception
    progress = [p.proto.text for p in at.get("progress")]
    assert any("12 of" in t for t in progress), progress
    at.button(key="tw_hour").click().run()
    assert "Forecast from the reading" in text_of(at)
    has_shap = importlib.util.find_spec("shap") is not None
    assert ("SHAP contributions" if has_shap else "permutation importance") in text_of(at)


def test_forecasting_page_compares_with_actuals_after_replay(app_env):
    at = run(ROOT / "app" / "views" / "twin.py")
    for _ in range(4):  # 4 hours: forecasts from the first 2 hours have reached their targets
        at.button(key="tw_hour").click().run()
    fc = run(ROOT / "app" / "views" / "forecasting.py")
    assert not fc.exception
    assert "Retrospective MAE" in text_of(fc) or "RETROSPECTIVE MAE" in text_of(fc).upper()
    table = fc.dataframe[0].value
    assert (table["Status"] == "observed").any() and (table["Status"].str.startswith("pending")).any()
    observed = table[table["Status"] == "observed"]
    assert observed["Actual (mg/dL)"].notna().all()


def test_evaluation_page_shows_stored_metrics(app_env):
    at = run(ROOT / "app" / "views" / "evaluation.py")
    reg = at.dataframe[0].value
    assert set(reg["Method"]) == {"Model (HistGB)", "Persistence", "Linear trend"}
    stored = app_env["report"]["sidecar"]["metrics"]["regression"]["patient_holdout"]["model"]["mae"]
    assert round(stored, 2) in set(reg["MAE (mg/dL)"])


def test_what_if_changes_only_through_model_inputs(app_env):
    at = run(ROOT / "app" / "views" / "whatif.py")
    at.radio(key="wi_mode").set_value("Choose a time").run()
    assert "No model input has changed" in text_of(at)
    at.slider(key="wi_since").set_value(30).run()
    assert "minutes_since_last_reading" in text_of(at)  # changed but unused: reported as such
    at.slider(key="wi_offset").set_value(40).run()
    assert not at.exception
    inputs = at.dataframe[0].value
    changed = set(inputs.loc[inputs["Changed"] == "yes", "Feature"])
    assert {"latest_glucose", "mean_60", "minutes_since_last_reading"} <= changed
    assert "HYPOTHETICAL" in text_of(at)


def test_registry_creates_a_patient_after_confirmation(app_env):
    at = run(ROOT / "app" / "views" / "registry.py")
    before = len(at.dataframe[0].value)
    at.text_input(key="reg_new_id").set_value("GT-FORM-0001")
    at.button(key="reg_preview").click().run()
    assert "Preview:" in text_of(at)
    create = at.button(key="reg_create")
    assert create.disabled  # confirmation required first
    at.checkbox(key="reg_confirm").check().run()
    at.button(key="reg_create").click().run()
    assert not at.exception
    assert "Created GT-FORM-0001" in text_of(at)
    assert len(at.dataframe[0].value) == before + 1


def test_registry_rejects_invalid_ids(app_env):
    at = run(ROOT / "app" / "views" / "registry.py")
    at.text_input(key="reg_new_id").set_value("x")
    at.button(key="reg_preview").click().run()
    assert any("Patient ID must be" in e.value for e in at.error)
