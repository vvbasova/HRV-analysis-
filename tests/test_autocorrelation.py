"""Verify FFT autocorrelation against the original direct calculation."""

import numpy as np
import pandas as pd
import pytest

from hrv.metrics import calculate_autocorrelation


@pytest.mark.parametrize("size", [2, 3, 128, 129, 130, 1000, 1001])
def test_fft_matches_direct(size: int) -> None:
    """Preserve all nonnegative lags for even and odd series lengths."""
    values = np.random.default_rng(42).normal(850, 50, size)
    centered = values - values.mean()
    expected = np.correlate(centered, centered, mode="full")[size - 1 :] / np.sum(centered**2)
    actual = calculate_autocorrelation(pd.Series(values))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
