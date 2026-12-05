"""Save graphical representations of HRV recordings and metrics."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from hrv.config import (
    ACF_FIGURE_SIZE,
    ACF_LAG_COUNT,
    DEFAULT_FIGURE_SIZE,
    MIN_POINCARE_PAIRS,
    POINCARE_ELLIPSE_ANGLE,
    POINCARE_ELLIPSE_LINE_WIDTH,
)
from hrv.metrics import calculate_poincare_metrics
from hrv.models import FloatArray


def save_histogram(counts: FloatArray, edges: FloatArray, output_path: Path) -> None:
    """Save a histogram using precomputed bin counts.

    Args:
        counts: Histogram bin counts.
        edges: Histogram bin boundaries.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(figsize=DEFAULT_FIGURE_SIZE)
    axes.bar(edges[:-1], counts, width=np.diff(edges), align="edge")
    figure.savefig(output_path)
    plt.close(figure)


def save_autocorrelation(autocorrelation: FloatArray, output_path: Path) -> None:
    """Save the original autocorrelation stem plot.

    Args:
        autocorrelation: Autocorrelation values from lag zero.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(figsize=ACF_FIGURE_SIZE)
    displayed = autocorrelation[:ACF_LAG_COUNT]
    if np.isfinite(displayed).any():
        axes.stem(range(displayed.size), displayed)
    else:
        axes.set_title("Автокорреляция не определена")
    figure.savefig(output_path)
    plt.close(figure)


def save_poincare(intervals: pd.Series[float], output_path: Path) -> None:
    """Save all adjacent RR pairs with a one-SD directional ellipse.

    Args:
        intervals: Filtered RR intervals in milliseconds.
        output_path: Destination PNG file.
    """
    values = cast(FloatArray, intervals.to_numpy(dtype=np.float64))
    x, y = values[:-1], values[1:]
    figure, axes = plt.subplots(figsize=DEFAULT_FIGURE_SIZE)
    axes.scatter(x, y)
    if x.size >= MIN_POINCARE_PAIRS:
        metrics = calculate_poincare_metrics(x, y)
        if metrics.sd1 > 0 or metrics.sd2 > 0:
            ellipse = Ellipse(
                xy=(metrics.center_x, metrics.center_y),
                width=2 * metrics.sd2,
                height=2 * metrics.sd1,
                edgecolor="r",
                fc="None",
                lw=POINCARE_ELLIPSE_LINE_WIDTH,
                angle=POINCARE_ELLIPSE_ANGLE,
            )
            axes.add_patch(ellipse)
    axes.autoscale_view()
    x_min, x_max = axes.get_xlim()
    y_min, y_max = axes.get_ylim()
    lower, upper = min(x_min, y_min), max(x_max, y_max)
    axes.plot([lower, upper], [lower, upper])
    axes.set_xlim(lower, upper)
    axes.set_ylim(lower, upper)
    axes.set_aspect("equal", adjustable="box")
    axes.set_xlabel("RR(i), мс")
    axes.set_ylabel("RR(i+1), мс")
    figure.savefig(output_path)
    plt.close(figure)


def save_rhythmogram(
    timestamps: list[float], intervals: pd.Series[float], output_path: Path
) -> None:
    """Save the original RR series against elapsed time.

    Args:
        timestamps: Start times in seconds.
        intervals: Filtered RR intervals.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(figsize=DEFAULT_FIGURE_SIZE)
    axes.scatter(timestamps, intervals)
    axes.plot(timestamps, intervals)
    axes.set_title("Кардиоритмограмма")
    figure.savefig(output_path)
    plt.close(figure)


def save_pulsogram(timestamps: FloatArray, intervals: FloatArray, output_path: Path) -> None:
    """Save the interpolated RR series on a regular time grid.

    Args:
        timestamps: Regular time grid in seconds.
        intervals: Interpolated RR values.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(figsize=DEFAULT_FIGURE_SIZE)
    axes.plot(timestamps, intervals)
    axes.scatter(timestamps, intervals)
    axes.set_title("Пульсограмма")
    figure.savefig(output_path)
    plt.close(figure)


def save_spectrum(frequencies: FloatArray, power: FloatArray, output_path: Path) -> None:
    """Save the one-sided spectrum in physical units.

    Args:
        frequencies: Frequencies to display.
        power: Corresponding spectral powers.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(figsize=DEFAULT_FIGURE_SIZE)
    axes.plot(frequencies, power)
    axes.set_xlabel("Частота, Гц")
    axes.set_ylabel("Мощность на бин, мс²")
    figure.savefig(output_path)
    plt.close(figure)
