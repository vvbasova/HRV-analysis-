"""Test HRV calculations against independently derived examples."""

import numpy as np
import pandas as pd
import pytest

from hrv.metrics import (
    build_histogram,
    calculate_autocorrelation,
    calculate_band_power,
    calculate_band_powers,
    calculate_histogram_metrics,
    calculate_spectrum,
    calculate_time_metrics,
    calculate_timestamps,
    classify_state,
    interpolate_intervals,
)


def test_time_metrics() -> None:
    """Check sample SDNN and adjacent differences on an asymmetric series."""
    result = calculate_time_metrics(pd.Series([800.0, 900.0, 1100.0]))
    assert result.mean == pytest.approx(2800 / 3)
    assert result.sdnn == pytest.approx((70000 / 3) ** 0.5)
    assert result.cv == pytest.approx((70000 / 3) ** 0.5 / (2800 / 3) * 100)
    assert result.rmssd == pytest.approx(25000**0.5)


def test_constant_series_time_metrics() -> None:
    """Identical intervals have zero variability."""
    result = calculate_time_metrics(pd.Series([800.0, 800.0, 800.0]))
    assert result.mean == pytest.approx(800.0)
    assert result.sdnn == pytest.approx(0.0)
    assert result.cv == pytest.approx(0.0)
    assert result.rmssd == pytest.approx(0.0)


def test_histogram_metrics() -> None:
    """Use the modal bin center and actual extrema of a nonuniform series."""
    intervals = pd.Series([800.0, 810.0, 820.0, 900.0, 1000.0])
    counts, edges = build_histogram(intervals)
    result = calculate_histogram_metrics(intervals, counts, edges)
    assert result.mode_amplitude == pytest.approx(60.0)
    assert result.mode_interval == pytest.approx(825.0)
    assert result.variation_range == pytest.approx(200.0)
    assert result.stress_index == pytest.approx(60 / (2 * 0.825 * 0.2))


def test_autocorrelation() -> None:
    """Check all nonnegative lags for centered values minus one, zero and one."""
    result = calculate_autocorrelation(pd.Series([800.0, 900.0, 1000.0]))
    np.testing.assert_allclose(result, [1.0, 0.0, -0.5], atol=1e-12)


def test_timestamps() -> None:
    """Use interval start times and convert milliseconds to seconds."""
    assert calculate_timestamps(pd.Series([800.0, 900.0, 850.0])) == pytest.approx([0.0, 0.8, 1.7])


def test_interpolation() -> None:
    """Reproduce a linear function on the legacy three-second grid."""
    times, values = interpolate_intervals(
        [0.0, 2.0, 4.0, 6.0, 8.0], pd.Series([800.0, 820.0, 840.0, 860.0, 880.0])
    )
    np.testing.assert_allclose(times, [0.0, 3.0, 6.0])
    np.testing.assert_allclose(values, [800.0, 830.0, 860.0])


def test_legacy_spectrum() -> None:
    """Check the FFT of an alternating centered sequence."""
    frequencies, coefficients = calculate_spectrum(pd.Series([800.0, 1000.0, 800.0, 1000.0]))
    np.testing.assert_allclose(frequencies, [0.0, 0.25, -0.5, -0.25])
    np.testing.assert_allclose(coefficients, [0.0, 0.0, -0.4, 0.0], atol=1e-12)


def test_band_power_boundaries() -> None:
    """Include the lower bound and optionally include the upper bound."""
    frequencies = np.array([0.0, 0.04, 0.1, 0.15, 0.4])
    power = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert calculate_band_power(frequencies, power, 0.04, 0.15) == pytest.approx(5.0)
    assert calculate_band_power(
        frequencies, power, 0.04, 0.15, include_upper=True
    ) == pytest.approx(9.0)


def test_legacy_band_powers() -> None:
    """Record the existing overlap at the ULF and VLF boundary."""
    frequencies = np.array([0.0, 0.015, 0.04, 0.15, 0.4])
    coefficients = np.array([1, 2, 3, 4, 5], dtype=np.complex128)
    result = calculate_band_powers(frequencies, coefficients)
    assert result.ulf == pytest.approx(5.0)
    assert result.vlf == pytest.approx(4.0)
    assert result.lf == pytest.approx(9.0)
    assert result.hf == pytest.approx(16.0)
    assert result.total == pytest.approx(34.0)


@pytest.mark.parametrize(
    ("sdnn", "stress_index", "expected"),
    [
        (69.99, 32.0, "сниженная вариабельность"),
        (70.0, 32.0, "нормальная вариабельность"),
        (99.99, 32.0, "нормальная вариабельность"),
        (100.0, 32.0, "повышенная вариабельность"),
        (80.0, 29.99, "нормальная вариабельность, расслабление"),
        (80.0, 30.0, "нормальная вариабельность"),
        (80.0, 35.0, "нормальная вариабельность"),
        (80.0, 35.01, "нормальная вариабельность, напряжение"),
    ],
)
def test_classify_state(sdnn: float, stress_index: float, expected: str) -> None:
    """Preserve classification at and around the original thresholds."""
    assert classify_state(sdnn, stress_index) == expected
