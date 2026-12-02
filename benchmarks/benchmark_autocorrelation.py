"""Compare direct, FFT and limited-lag autocorrelation runtimes."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from benchmarks.benchmark_metrics import MAX_ACF_SIZE, SEED, SIZES, measure
from hrv.config import ACF_LAG_COUNT
from hrv.metrics import calculate_autocorrelation
from hrv.models import FloatArray


def direct_autocorrelation(intervals: pd.Series[float]) -> FloatArray:
    """Compute all nonnegative lags using the baseline algorithm."""
    centered = intervals - intervals.mean()
    result = np.correlate(centered, centered, mode="full")[centered.size - 1 :] / np.sum(
        centered**2
    )
    return np.asarray(result, dtype=np.float64)


def limited_autocorrelation(intervals: pd.Series[float]) -> FloatArray:
    """Compute only the nonnegative lags used by the current plot."""
    values = (intervals - intervals.mean()).to_numpy(dtype=np.float64)
    size = values.size
    result = np.array(
        [np.dot(values[: size - lag], values[lag:]) for lag in range(min(size, ACF_LAG_COUNT))],
        dtype=np.float64,
    )
    return np.asarray(result / np.sum(values**2), dtype=np.float64)


def benchmark_size(size: int) -> None:
    """Compare algorithms on the same reproducible RR series."""
    intervals = pd.Series(np.random.default_rng(SEED).normal(850, 50, size))
    operations: dict[str, Callable[[], object]] = {
        "fft": lambda: calculate_autocorrelation(intervals),
        "limited": lambda: limited_autocorrelation(intervals),
    }
    if size <= MAX_ACF_SIZE:
        operations["direct"] = lambda: direct_autocorrelation(intervals)
    for name, operation in operations.items():
        print(f"{name},{size},{measure(operation):.6f}")


def main() -> None:
    """Print comparative timings as CSV."""
    print("algorithm,size,median_ms")
    for size in SIZES:
        benchmark_size(size)


if __name__ == "__main__":
    main()
