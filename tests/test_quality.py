import pandas as pd
import pytest

from glucotwin.ingestion.quality import compute_quality


def _frame(minutes):
    base = pd.Timestamp("2026-06-01T00:00:00")
    return pd.DataFrame({
        "patient_id": ["GT-SYN-0001"] * len(minutes),
        "timestamp": [base + pd.Timedelta(minutes=m) for m in minutes],
        "glucose_mg_dl": [120.0] * len(minutes),
    })


def test_single_gap_is_detected_with_correct_length():
    minutes = [0, 5, 10, 15, 35, 40, 45]  # 20-minute gap between 15 and 35
    quality = compute_quality(_frame(minutes), interval_min=5)[0]
    assert len(quality.gaps) == 1
    assert quality.gaps[0].minutes == pytest.approx(20.0)
    assert quality.longest_gap_min == pytest.approx(20.0)


def test_coverage_reflects_missing_slots():
    minutes = [0, 5, 10, 15, 35, 40, 45]
    quality = compute_quality(_frame(minutes), interval_min=5)[0]
    assert quality.observations == 7
    assert quality.expected_samples == 10
    assert quality.missing_samples == 3
    assert quality.coverage_pct == pytest.approx(70.0)


def test_normal_jitter_below_threshold_is_not_a_gap():
    minutes = [0, 5, 11, 16, 21]  # 6-minute step is below 1.5 * 5 = 7.5
    quality = compute_quality(_frame(minutes), interval_min=5)[0]
    assert quality.gaps == ()


def test_empty_frame_returns_no_quality_entries():
    empty = pd.DataFrame(columns=["patient_id", "timestamp", "glucose_mg_dl"])
    assert compute_quality(empty) == []


def test_single_observation_has_no_interval():
    quality = compute_quality(_frame([0]), interval_min=5)[0]
    assert quality.median_interval_min is None
    assert quality.gaps == ()
