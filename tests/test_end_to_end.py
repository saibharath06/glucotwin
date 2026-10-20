"""Stage 2 end-to-end check: run the demo build script as a user would, then inspect the database."""

import subprocess
import sys
from pathlib import Path

from glucotwin.db import connect

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_demo_build_script_runs_and_produces_consistent_database(tmp_path):
    db = tmp_path / "demo.sqlite"
    demo_dir = tmp_path / "demo"
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "build_demo_db.py"),
         "--db", str(db), "--demo-dir", str(demo_dir),
         "--patients", "3", "--days", "2", "--seed", "123"],
        capture_output=True, text=True, cwd=PROJECT_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "accounting balances: True" in result.stdout

    conn = connect(db)
    try:
        patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        observations = conn.execute("SELECT COUNT(*) FROM sensor_observations").fetchone()[0]
        labels = {r[0] for r in conn.execute("SELECT DISTINCT synthetic_status FROM patients")}
        imports = conn.execute("SELECT COUNT(*) FROM dataset_imports").fetchone()[0]
    finally:
        conn.close()

    assert patients == 3
    assert observations == 3 * 2 * 288
    assert labels == {"simulated_integrated_cohort"}
    assert imports == 1  # the messy export is validated only, never committed
    assert (demo_dir / "cgm_synthetic_seed123.csv").exists()
    assert (demo_dir / "cgm_messy_export_seed123.csv").exists()


def test_demo_build_refuses_to_overwrite_without_reset(tmp_path):
    db = tmp_path / "demo.sqlite"
    args = [sys.executable, str(PROJECT_ROOT / "scripts" / "build_demo_db.py"),
            "--db", str(db), "--demo-dir", str(tmp_path / "d"), "--patients", "2", "--days", "1"]
    first = subprocess.run(args, capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert first.returncode == 0, first.stderr
    second = subprocess.run(args, capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert second.returncode == 1
    assert "--reset" in second.stderr
