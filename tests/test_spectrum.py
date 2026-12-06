"""Verify physical frequency units and FFT power normalization."""

import numpy as np
import pytest

from hrv.config import SPECTRAL_SAMPLING_RATE_HZ
from hrv.metrics import calculate_band_powers, calculate_spectrum


@pytest.mark.parametrize("size", [4000, 4001])
def test_power_conservation(size: int) -> None:
    """One-sided boxcar bin powers sum to the population variance."""
    values = np.random.default_rng(42).normal(850, 50, size)
    _, power = calculate_spectrum(values)
    assert float(power.sum()) == pytest.approx(float(np.var(values)))


def test_known_frequencies() -> None:
    """Recover the frequencies and powers of two bin-aligned sinusoids."""
    times = np.arange(4000) / SPECTRAL_SAMPLING_RATE_HZ
    values = 800 + 20 * np.sin(2 * np.pi * 0.1 * times) + 10 * np.sin(2 * np.pi * 0.25 * times)
    frequencies, power = calculate_spectrum(values)
    result = calculate_band_powers(frequencies, power)
    assert result.lf == pytest.approx(200.0)
    assert result.hf == pytest.approx(50.0)
    assert result.total == pytest.approx(250.0)
    assert result.lf / result.hf == pytest.approx(4.0)


def test_constant_spectrum() -> None:
    """A constant signal has zero power after mean removal."""
    frequencies, power = calculate_spectrum(np.full(100, 800.0))
    assert not np.any(power)
    assert calculate_band_powers(frequencies, power).total == 0.0


@pytest.mark.parametrize("size", [0, 1])
def test_insufficient_spectrum(size: int) -> None:
    """Reject spectra with insufficient observations."""
    with pytest.raises(ValueError):
        calculate_spectrum(np.zeros(size))
