"""Verify corrected histogram definitions and edge cases."""

import numpy as np
import pandas as pd
import pytest

from hrv.metrics import build_histogram, calculate_histogram_metrics


def test_histogram_covers_filter_bounds() -> None:
    """Include both accepted bounds and every observation."""
    intervals = pd.Series([300.0, 350.0, 1250.0, 1999.0, 2000.0])
    counts, edges = build_histogram(intervals)
    assert edges[0] == 300.0
    assert edges[-1] == 2000.0
    assert counts.sum() == intervals.size
    assert counts[0] == 1
    assert counts[-1] == 2


def test_tied_mode_uses_lower_bin() -> None:
    """Choose the lower modal center deterministically when counts tie."""
    intervals = pd.Series([810.0, 910.0])
    result = calculate_histogram_metrics(intervals, *build_histogram(intervals))
    assert result.mode_interval == 825.0
    assert result.mode_amplitude == 50.0


def test_fractional_range() -> None:
    """Preserve fractional milliseconds in the variation range."""
    intervals = pd.Series([800.25, 900.75])
    result = calculate_histogram_metrics(intervals, *build_histogram(intervals))
    assert result.variation_range == pytest.approx(100.5)


def test_constant_series() -> None:
    """A constant series has zero range and undefined stress index."""
    intervals = pd.Series([800.0, 800.0])
    result = calculate_histogram_metrics(intervals, *build_histogram(intervals))
    assert result.mode_amplitude == 100.0
    assert result.mode_interval == 825.0
    assert result.variation_range == 0.0
    assert np.isnan(result.stress_index)


def test_incomplete_histogram() -> None:
    """Reject a histogram that excludes filtered observations."""
    intervals = pd.Series([800.0, 900.0])
    with pytest.raises(ValueError, match="cover all"):
        calculate_histogram_metrics(intervals, np.array([1.0]), np.array([800.0, 850.0]))
