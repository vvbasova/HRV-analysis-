"""Verify input validation and undefined metric handling."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hrv.metrics import (
    build_histogram,
    calculate_autocorrelation,
    calculate_histogram_metrics,
    calculate_time_metrics,
    classify_state,
    safe_ratio,
)
from hrv.models import BandPowers
from hrv.preprocessing import load_intervals, remove_artifacts, remove_outliers
from hrv.reporting import print_band_powers
from hrv.visualization import save_autocorrelation, save_poincare


@pytest.mark.parametrize(
    "content", ["", "800\nabc\n", "800,900\n", "800\nNaN\n", "800\ninf\n", "800\n\n900\n"]
)
def test_invalid_csv(tmp_path: Path, content: str) -> None:
    """Reject malformed or nonfinite input rather than silently dropping it."""
    path = tmp_path / "subject_bad.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_intervals(path)


def test_valid_csv(tmp_path: Path) -> None:
    """Accept a finite numeric column, preserving order and fractional values."""
    path = tmp_path / "subject_good.csv"
    path.write_text("800\n900.5\n", encoding="utf-8")
    assert load_intervals(path).tolist() == [800.0, 900.5]


def test_all_outliers() -> None:
    """Return an empty result if no interval survives the first filter."""
    assert remove_artifacts(remove_outliers(pd.Series([100.0, 3000.0]))) == []


@pytest.mark.parametrize("values", [[], [800.0]])
def test_insufficient_time_metrics(values: list[float]) -> None:
    """Reject a series too short for sample SDNN or RMSSD."""
    with pytest.raises(ValueError):
        calculate_time_metrics(pd.Series(values, dtype=float))


def test_constant_acf() -> None:
    """A constant series has undefined normalized autocorrelation."""
    with np.errstate(divide="raise", invalid="raise"):
        result = calculate_autocorrelation(pd.Series([800.0, 800.0]))
    assert result.shape == (2,)
    assert np.isnan(result).all()


def test_empty_acf() -> None:
    """An empty series has no autocorrelation lags."""
    assert calculate_autocorrelation(pd.Series([], dtype=float)).size == 0


def test_empty_histogram() -> None:
    """Do not fabricate a mode or stress index when all bins are empty."""
    intervals = pd.Series([], dtype=float)
    counts, edges = build_histogram(intervals)
    result = calculate_histogram_metrics(intervals, counts, edges)
    assert np.isnan(result.mode_amplitude)
    assert np.isnan(result.mode_interval)
    assert np.isnan(result.stress_index)
    assert np.isnan(result.variation_range)
    assert "не определён" in classify_state(80.0, result.stress_index)


def test_zero_power(capsys: pytest.CaptureFixture[str]) -> None:
    """Report undefined ratios without division-by-zero errors."""
    assert np.isnan(safe_ratio(1.0, 0.0))
    assert safe_ratio(0.0, 2.0) == 0.0
    with np.errstate(divide="raise", invalid="raise"):
        print_band_powers(BandPowers(0.0, 0.0, 0.0, 0.0))
    assert "nan" in capsys.readouterr().out


def test_short_plots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Save plots for short and constant series with matching axis lengths."""
    monkeypatch.setattr("hrv.visualization.ACF_FIGURE_SIZE", (3, 2))
    monkeypatch.setattr("hrv.visualization.DEFAULT_FIGURE_SIZE", (3, 2))
    acf_path = tmp_path / "acf.png"
    poincare_path = tmp_path / "poincare.png"
    save_autocorrelation(np.array([1.0, -0.5]), acf_path)
    save_poincare(pd.Series([800.0, 900.0]), poincare_path)
    assert acf_path.stat().st_size > 0
    assert poincare_path.stat().st_size > 0
    save_autocorrelation(np.array([np.nan, np.nan]), acf_path)
    assert acf_path.stat().st_size > 0
