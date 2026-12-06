"""Filter RR intervals before analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hrv.config import MAX_INTERVAL_MS, MAX_RELATIVE_INTERVAL_CHANGE, MIN_INTERVAL_MS


def load_intervals(file_path: Path) -> pd.Series[float]:
    """Read and validate a single-column RR interval CSV.

    Args:
        file_path: Path to a headerless CSV.

    Returns:
        Finite numeric RR intervals in milliseconds.

    Raises:
        ValueError: If the input is empty, nonnumeric or not single-column.
    """
    table = pd.read_csv(file_path, header=None, skip_blank_lines=False)
    if table.empty or table.shape[1] != 1:
        msg = "Expected a non-empty CSV with exactly one column."
        raise ValueError(msg)
    intervals = pd.to_numeric(table.iloc[:, 0], errors="raise").astype(float)
    if not np.isfinite(intervals.to_numpy()).all():
        msg = "RR intervals must be finite numbers."
        raise ValueError(msg)
    return intervals


def remove_outliers(intervals: pd.Series[float]) -> list[float]:
    """Keep intervals within the configured inclusive bounds.

    Args:
        intervals: Original RR intervals in milliseconds.

    Returns:
        Valid intervals in their original order.
    """
    return intervals[intervals.between(MIN_INTERVAL_MS, MAX_INTERVAL_MS)].tolist()


def remove_artifacts(intervals: list[float]) -> list[float]:
    """Reject intervals that differ excessively from the last accepted value.

    Args:
        intervals: Series after outlier removal.

    Returns:
        Accepted intervals in their original order.
    """
    if not intervals:
        return []
    filtered_intervals = [intervals[0]]
    for interval in intervals[1:]:
        previous_interval = filtered_intervals[-1]
        if abs(interval - previous_interval) / previous_interval < MAX_RELATIVE_INTERVAL_CHANGE:
            filtered_intervals.append(interval)
    return filtered_intervals
