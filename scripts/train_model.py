#!/usr/bin/env python3
"""Train and evaluate the 120-minute glucose forecaster from the GlucoTwin database.

Writes models/glucose_forecaster.joblib, a JSON sidecar next to it, and one row
per (split, task, method) to the model_evaluations table. All reported metrics
are computed on held-out data in this run; nothing is hard-coded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# Windows consoles may not use UTF-8; never crash on a non-ASCII character in a message.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from glucotwin.config import DEFAULT_DB_PATH, MODELS_DIR  # noqa: E402
from glucotwin.db import init_db  # noqa: E402
from glucotwin.errors import GlucoTwinError  # noqa: E402
from glucotwin.ml.train import TrainingConfig, train_and_evaluate  # noqa: E402


def _fmt(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--seed", type=int, default=TrainingConfig.seed)
    parser.add_argument("--test-fraction", type=float, default=TrainingConfig.test_fraction)
    args = parser.parse_args(argv)

    if not args.db.exists():
        print(f"Database not found at {args.db}. Build it first: python scripts/build_demo_db.py", file=sys.stderr)
        return 1
    try:
        init_db(args.db)  # upgrade an older demo database in place (additive migration)
        report = train_and_evaluate(
            args.db, args.models_dir, TrainingConfig(seed=args.seed, test_fraction=args.test_fraction)
        )
    except GlucoTwinError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    side = report["sidecar"]
    desc = side["dataset_description"]
    print(f"Model version: {report['model_version']}")
    print(f"Artifacts:     {report['model_path']}\n               {report['sidecar_path']}")
    print(f"Patients:      train {desc['train_patients']}\n               test  {desc['test_patients']}")
    print(f"Windows:       {desc['windows_with_regression_target']} (with a 120-min target)")
    for split, results in side["metrics"]["regression"].items():
        print(f"\n120-minute forecast, {split}:")
        for method, m in results.items():
            print(f"  {method:<13} MAE {m['mae']:6.2f}  RMSE {m['rmse']:6.2f} mg/dL  (n={m['n_samples']}, patients={m['n_patients']})")
    for name, cmp in side["baseline_comparisons"].items():
        verdict = "beats" if cmp["model_better"] else "DOES NOT beat"
        print(f"  -> model {verdict} {name.split('_vs_')[1]} on held-out patients "
              f"({_fmt(cmp['relative_mae_change_pct'], 1)}% MAE change)")
    status = side["classifier_status"]
    if status["trained"]:
        for split, results in side["metrics"]["event"].items():
            print(f"\nEvent (any reading > threshold in next 120 min), {split}:")
            for method, m in results.items():
                cm = m["confusion_matrix"]
                print(f"  {method:<17} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  "
                      f"PR-AUC {_fmt(m['pr_auc'], 3)}  TP {cm['tp']} FP {cm['fp']} FN {cm['fn']} TN {cm['tn']}  "
                      f"(n={m['n_samples']}, positives={m['n_positive']})")
    else:
        print(f"\nEvent classifier not trained: {status.get('reason')}")
    print("\nThese results describe synthetic data only and are not evidence of clinical performance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
