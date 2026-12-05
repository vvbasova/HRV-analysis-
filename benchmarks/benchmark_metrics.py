"""Measure median runtime of individual HRV operations on synthetic data."""

from collections.abc import Callable
from statistics import median
from timeit import repeat

import numpy as np
import pandas as pd

from hrv.metrics import (
    calculate_autocorrelation,
    calculate_band_powers,
    calculate_spectrum,
    calculate_time_metrics,
    calculate_timestamps,
    interpolate_intervals,
)
from hrv.preprocessing import remove_artifacts, remove_outliers

SEED = 42
SIZES = (1_000, 5_000, 10_000, 50_000, 100_000)
MAX_ACF_SIZE = 10_000
REPEATS = 5
CALLS = 3


def measure(operation: Callable[[], object]) -> float:
    """Measure median runtime per call in milliseconds.

    Args:
        operation: Function to execute without arguments.

    Returns:
        Median elapsed milliseconds per call across repeated batches.
    """
    operation()
    durations = repeat(operation, repeat=REPEATS, number=CALLS)
    return median(durations) / CALLS * 1000


def benchmark_size(size: int) -> None:
    """Measure each operation on a reproducible numeric series.

    Args:
        size: Number of synthetic RR intervals.
    """
    rng = np.random.default_rng(SEED)
    intervals = pd.Series(rng.normal(850, 50, size))
    interval_list = intervals.tolist()
    timestamps = calculate_timestamps(intervals)
    _, interpolated = interpolate_intervals(timestamps, intervals)
    frequencies, power = calculate_spectrum(interpolated)
    operations: dict[str, Callable[[], object]] = {
        "remove_outliers": lambda: remove_outliers(intervals),
        "remove_artifacts": lambda: remove_artifacts(interval_list),
        "calculate_time_metrics": lambda: calculate_time_metrics(intervals),
        "calculate_timestamps": lambda: calculate_timestamps(intervals),
        "interpolate_intervals": lambda: interpolate_intervals(timestamps, intervals),
        "calculate_spectrum": lambda: calculate_spectrum(interpolated),
        "calculate_band_powers": lambda: calculate_band_powers(frequencies, power),
    }
    operations["calculate_autocorrelation"] = lambda: calculate_autocorrelation(intervals)
    for name, operation in operations.items():
        elapsed_ms = measure(operation)
        print(f"{name},{size},{elapsed_ms:.6f}")


def main() -> None:
    """Print benchmark results as CSV to standard output."""
    print("function,size,median_ms")
    for size in SIZES:
        benchmark_size(size)


if __name__ == "__main__":
    main()
