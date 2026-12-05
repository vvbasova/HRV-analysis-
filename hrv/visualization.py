"""Save graphical representations of HRV recordings and metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from hrv.config import (
    ACF_FIGURE_SIZE,
    ACF_LAG_COUNT,
    DEFAULT_FIGURE_SIZE,
    POINCARE_AXIS_MAX_MS,
    POINCARE_AXIS_MIN_MS,
    POINCARE_ELLIPSE_ANGLE,
    POINCARE_ELLIPSE_CENTER,
    POINCARE_ELLIPSE_HEIGHT,
    POINCARE_ELLIPSE_LINE_WIDTH,
    POINCARE_ELLIPSE_WIDTH,
    POINCARE_INTERVAL_COUNT,
)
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
    """Save the adjacent-interval scatter plot with its legacy ellipse.

    Args:
        intervals: Filtered RR intervals.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(figsize=DEFAULT_FIGURE_SIZE)
    axes.set_xlim(POINCARE_AXIS_MIN_MS, POINCARE_AXIS_MAX_MS)
    axes.set_ylim(POINCARE_AXIS_MIN_MS, POINCARE_AXIS_MAX_MS)
    displayed = intervals.iloc[:POINCARE_INTERVAL_COUNT]
    axes.scatter(displayed.iloc[:-1], displayed.iloc[1:])
    diagonal = range(POINCARE_AXIS_MIN_MS, POINCARE_AXIS_MAX_MS)
    axes.plot(diagonal, diagonal)
    ellipse = Ellipse(
        xy=POINCARE_ELLIPSE_CENTER,
        width=POINCARE_ELLIPSE_WIDTH,
        height=POINCARE_ELLIPSE_HEIGHT,
        edgecolor="r",
        fc="None",
        ls="solid",
        lw=POINCARE_ELLIPSE_LINE_WIDTH,
        angle=POINCARE_ELLIPSE_ANGLE,
    )
    axes.add_patch(ellipse)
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
