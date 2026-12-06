"""Test the data models used in HRV reports."""

import pytest

from hrv.models import SubjectResult


def test_summary_record_rounding() -> None:
    """Round output values without changing the stored metrics."""
    result = SubjectResult("subject_01", 800.123, 80.126, 50.123, 32.123, 1.234, 0.678, "state")
    assert result.to_record() == {
        "subject": "subject_01",
        "mean": 800.12,
        "sdnn": 80.13,
        "rmssd": 50.12,
        "stress_index": 32.12,
        "lf_hf": 1.23,
        "hurst": 0.68,
        "state": "state",
    }
    assert result.mean == pytest.approx(800.123)
