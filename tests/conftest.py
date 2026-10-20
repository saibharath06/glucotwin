"""Shared pytest fixtures. Every test gets its own temporary database."""

from __future__ import annotations

import pytest

from glucotwin.db import init_db
from glucotwin.synthetic.cohort import build_demo_cohort


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.sqlite"
    init_db(path)
    return path


@pytest.fixture(scope="session")
def small_cohort():
    return build_demo_cohort(n_patients=3, seed=7, days=2)


# --- Stage A-D fixtures --------------------------------------------------------

import shutil  # noqa: E402
from datetime import datetime  # noqa: E402

from glucotwin import repository  # noqa: E402
from glucotwin.db import connect  # noqa: E402

TRAIN_NOW = datetime(2026, 7, 1, 12, 0, 0)


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory):
    """A 6-patient, 3-day synthetic database with a model trained into a temp folder.

    Session-scoped because training takes a few seconds. Tests that write must copy
    it with the `trained_copy` fixture instead of modifying it.
    """
    from glucotwin.ml.train import train_and_evaluate
    from tests.helpers import load_cohort

    base = tmp_path_factory.mktemp("trained")
    db = base / "train.sqlite"
    init_db(db)
    cohort = build_demo_cohort(n_patients=6, seed=11, days=3)
    load_cohort(db, cohort, base)
    conn = connect(db)
    try:
        with conn:
            for p in cohort.profiles:
                repository.upsert_patient_provenance(conn, p.patient_id, generator="test", seed=11, created_via="pytest")
    finally:
        conn.close()
    models = base / "models"
    report = train_and_evaluate(db, models, now=TRAIN_NOW)
    return {"db": db, "models": models, "report": report, "cohort": cohort}


@pytest.fixture
def trained_copy(trained_env, tmp_path):
    db = tmp_path / "copy.sqlite"
    shutil.copy(trained_env["db"], db)
    return {**trained_env, "db": db}
