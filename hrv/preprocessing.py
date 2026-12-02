"""Filter RR intervals before analysis."""

from __future__ import annotations

import pandas as pd

from hrv.config import MAX_INTERVAL_MS, MAX_RELATIVE_INTERVAL_CHANGE, MIN_INTERVAL_MS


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
        intervals: Non-empty series after outlier removal.

    Returns:
        Accepted intervals in their original order.
    """
    filtered_intervals = [intervals[0]]
    for interval in intervals[1:]:
        previous_interval = filtered_intervals[-1]
        if abs(interval - previous_interval) / previous_interval < MAX_RELATIVE_INTERVAL_CHANGE:
            filtered_intervals.append(interval)
    return filtered_intervals
