"""Test RR interval filtering."""

import pandas as pd

from hrv.preprocessing import remove_artifacts, remove_outliers


def test_remove_outliers_keeps_boundaries() -> None:
    """Keep both limits and preserve input order."""
    intervals = pd.Series([299.0, 300.0, 800.0, 2000.0, 2001.0, 700.0])
    assert remove_outliers(intervals) == [300.0, 800.0, 2000.0, 700.0]


def test_remove_outliers_rejects_all_invalid_values() -> None:
    """Return an empty list when no intervals are valid."""
    assert remove_outliers(pd.Series([100.0, 2500.0])) == []


def test_remove_artifacts_uses_last_accepted_interval() -> None:
    """Compare against the last accepted value rather than the previous sample."""
    assert remove_artifacts([800.0, 1200.0, 1100.0, 850.0]) == [800.0, 850.0]


def test_remove_artifacts_rejects_exact_threshold() -> None:
    """Reject a change of exactly twenty percent."""
    assert remove_artifacts([1000.0, 1200.0, 800.0, 1100.0]) == [1000.0, 1100.0]


def test_remove_artifacts_keeps_single_interval() -> None:
    """Keep the initial reference interval."""
    assert remove_artifacts([800.0]) == [800.0]
