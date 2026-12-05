"""Compute HRV metrics using the existing analysis algorithms."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import correlate, periodogram

from hrv.config import (
    HF_UPPER_BOUND,
    HISTOGRAM_BIN_WIDTH_MS,
    INTERPOLATION_STEP_SECONDS,
    LF_UPPER_BOUND,
    MAX_INTERVAL_MS,
    MILLISECONDS_PER_SECOND,
    MIN_ANALYSIS_INTERVALS,
    MIN_INTERVAL_MS,
    MIN_POINCARE_PAIRS,
    SDNN_HIGH_THRESHOLD_MS,
    SDNN_LOW_THRESHOLD_MS,
    SPECTRAL_SAMPLING_RATE_HZ,
    STRESS_INDEX_RELAXATION_THRESHOLD,
    STRESS_INDEX_TENSION_THRESHOLD,
    ULF_UPPER_BOUND,
    VLF_UPPER_BOUND,
)
from hrv.models import BandPowers, FloatArray, HistogramMetrics, PoincareMetrics, TimeMetrics


def calculate_time_metrics(intervals: pd.Series[float]) -> TimeMetrics:
    """Calculate mean, sample SDNN, coefficient of variation and RMSSD.

    Args:
        intervals: Filtered RR intervals with at least two observations.

    Returns:
        Time-domain metrics, without rounding.
    """
    values = intervals.to_numpy(dtype=np.float64)
    if values.size < MIN_ANALYSIS_INTERVALS:
        msg = "At least two intervals are required for time-domain metrics."
        raise ValueError(msg)
    mean_interval = float(np.mean(values))
    sdnn = float(np.std(values, ddof=1))
    cv = safe_ratio(sdnn, mean_interval) * 100
    rmssd = float(np.sqrt(np.mean(np.diff(values) ** 2)))
    return TimeMetrics(mean_interval, sdnn, cv, rmssd)


def calculate_poincare_metrics(x: FloatArray, y: FloatArray) -> PoincareMetrics:
    """Calculate the centroid and sample deviations of adjacent RR pairs.

    Args:
        x: First RR interval of each pair, in milliseconds.
        y: Second RR interval of each pair, in milliseconds.

    Returns:
        Centroid and standard deviations perpendicular and parallel to y=x.

    Raises:
        ValueError: If the arrays are incompatible or fewer than two pairs exist.
    """
    if x.ndim != 1 or x.shape != y.shape or x.size < MIN_POINCARE_PAIRS:
        msg = "At least two matching one-dimensional RR pairs are required."
        raise ValueError(msg)
    return PoincareMetrics(
        center_x=float(np.mean(x)),
        center_y=float(np.mean(y)),
        sd1=float(np.std((y - x) / np.sqrt(2), ddof=1)),
        sd2=float(np.std((x + y) / np.sqrt(2), ddof=1)),
    )


def build_histogram(intervals: pd.Series[float]) -> tuple[FloatArray, FloatArray]:
    """Build a 50 ms histogram covering the entire accepted RR range.

    Args:
        intervals: Filtered RR intervals in milliseconds.

    Returns:
        Bin counts and edges as floating-point arrays.
    """
    counts, edges = np.histogram(
        intervals,
        bins=range(MIN_INTERVAL_MS, MAX_INTERVAL_MS + 1, HISTOGRAM_BIN_WIDTH_MS),
    )
    return counts.astype(np.float64), edges.astype(np.float64)


def calculate_histogram_metrics(
    intervals: pd.Series[float], counts: FloatArray, edges: FloatArray
) -> HistogramMetrics:
    """Calculate modal-bin metrics and untransformed Baevsky stress index.

    Args:
        intervals: Filtered RR intervals in milliseconds.
        counts: Counts from the histogram of these intervals.
        edges: Histogram edges in milliseconds.

    Returns:
        Mode amplitude in percent, modal center and range in milliseconds,
        and stress index calculated using seconds.

    Raises:
        ValueError: If histogram dimensions or coverage are inconsistent.
    """
    if edges.size != counts.size + 1 or counts.sum() != intervals.size:
        msg = "Histogram must cover all filtered RR intervals."
        raise ValueError(msg)
    if intervals.empty:
        return HistogramMetrics(float("nan"), float("nan"), float("nan"), float("nan"))

    # In a tie, argmax selects the first (lowest) modal bin.
    mode_index = int(np.argmax(counts))
    mode_interval = float((edges[mode_index] + edges[mode_index + 1]) / 2)
    mode_amplitude = float(counts[mode_index] / intervals.size * 100)
    variation_range = float(intervals.max() - intervals.min())
    mode_seconds = mode_interval / MILLISECONDS_PER_SECOND
    range_seconds = variation_range / MILLISECONDS_PER_SECOND
    stress_index = safe_ratio(mode_amplitude, 2 * mode_seconds * range_seconds)
    return HistogramMetrics(mode_amplitude, mode_interval, variation_range, stress_index)


def calculate_autocorrelation(intervals: pd.Series[float]) -> FloatArray:
    """Compute the normalized autocorrelation at nonnegative lags using FFT.

    Args:
        intervals: Filtered RR intervals.

    Returns:
        Autocorrelation values starting at lag zero.
    """
    centered_intervals = intervals - intervals.mean()
    if intervals.empty:
        return np.empty(0, dtype=np.float64)
    denominator = float(np.sum(centered_intervals**2))
    if denominator == 0:
        return np.full(intervals.size, np.nan, dtype=np.float64)
    autocorrelation = (
        correlate(centered_intervals, centered_intervals, mode="full", method="fft")[
            centered_intervals.size - 1 :
        ]
        / denominator
    )
    return np.asarray(autocorrelation, dtype=np.float64)


def calculate_timestamps(intervals: pd.Series[float]) -> list[float]:
    """Calculate the start time of each RR interval in seconds.

    Args:
        intervals: Filtered RR intervals in milliseconds.

    Returns:
        Elapsed times starting at zero.
    """
    values = intervals.to_numpy(dtype=np.float64)
    timestamps = np.zeros(values.size, dtype=np.float64)
    np.cumsum(values[:-1], out=timestamps[1:])
    return cast(list[float], (timestamps / MILLISECONDS_PER_SECOND).tolist())


def interpolate_intervals(
    timestamps: list[float], intervals: pd.Series[float]
) -> tuple[FloatArray, FloatArray]:
    """Resample the RR series on a regular time grid.

    Args:
        timestamps: Start times in seconds.
        intervals: Corresponding RR intervals.

    Returns:
        Regular timestamps and cubic spline values.
    """
    regular_timestamps = np.arange(0, timestamps[-1], INTERPOLATION_STEP_SECONDS)
    spline = CubicSpline(timestamps, intervals)
    return regular_timestamps, spline(regular_timestamps)


def calculate_spectrum(values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute one-sided FFT bin powers of the regularly sampled RR series.

    Args:
        values: Interpolated RR intervals in milliseconds at the configured rate.

    Returns:
        Frequencies in Hz and power per frequency bin in ms².
    """
    if values.size < MIN_ANALYSIS_INTERVALS:
        msg = "At least two resampled values are required for spectral analysis."
        raise ValueError(msg)
    frequencies, power = periodogram(
        values,
        fs=SPECTRAL_SAMPLING_RATE_HZ,
        window="boxcar",
        detrend="constant",
        return_onesided=True,
        scaling="spectrum",
    )
    return np.asarray(frequencies, dtype=np.float64), np.asarray(power, dtype=np.float64)


def calculate_band_power(
    frequencies: FloatArray,
    power: FloatArray,
    lower: float,
    upper: float,
    *,
    include_upper: bool = False,
) -> float:
    """Sum spectral power in one frequency band using a boolean mask.

    Args:
        frequencies: Frequency for each spectral coefficient.
        power: Power of each coefficient.
        lower: Inclusive lower frequency bound.
        upper: Upper frequency bound.
        include_upper: Whether the upper bound is inclusive.

    Returns:
        Summed power within the selected band.
    """
    if frequencies.shape != power.shape:
        msg = "Frequencies and power must have matching shapes."
        raise ValueError(msg)

    upper_mask = frequencies <= upper if include_upper else frequencies < upper
    mask = (frequencies >= lower) & upper_mask
    return float(np.sum(power[mask]))


def calculate_band_powers(frequencies: FloatArray, power: FloatArray) -> BandPowers:
    """Sum one-sided bin powers in disjoint HRV frequency bands.

    Args:
        frequencies: Nonnegative frequencies in Hz.
        power: Power per frequency bin in ms².

    Returns:
        HF, LF, VLF and ULF powers in ms²; DC is excluded.
    """
    if frequencies.shape != power.shape:
        msg = "Frequencies and power must have matching shapes."
        raise ValueError(msg)
    positive = frequencies > 0
    return BandPowers(
        hf=calculate_band_power(
            frequencies, power, LF_UPPER_BOUND, HF_UPPER_BOUND, include_upper=True
        ),
        lf=calculate_band_power(frequencies, power, VLF_UPPER_BOUND, LF_UPPER_BOUND),
        vlf=calculate_band_power(frequencies, power, ULF_UPPER_BOUND, VLF_UPPER_BOUND),
        ulf=calculate_band_power(frequencies[positive], power[positive], 0, ULF_UPPER_BOUND),
    )


def safe_ratio(numerator: float, denominator: float) -> float:
    """Return a ratio or NaN if its denominator is zero.

    Args:
        numerator: Dividend.
        denominator: Divisor.

    Returns:
        Ratio or NaN for an undefined division.
    """
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def classify_state(sdnn: float, stress_index: float) -> str:
    """Apply the original rule-based classification.

    Args:
        sdnn: Sample standard deviation of RR intervals.
        stress_index: Stress index evaluated using classification thresholds.

    Returns:
        Description.
    """
    if sdnn < SDNN_LOW_THRESHOLD_MS:
        state = "сниженная вариабельность"
    elif sdnn < SDNN_HIGH_THRESHOLD_MS:
        state = "нормальная вариабельность"
    else:
        state = "повышенная вариабельность"
    if not np.isfinite(stress_index):
        state += ", индекс напряжения не определён"
    elif stress_index > STRESS_INDEX_TENSION_THRESHOLD:
        state += ", напряжение"
    elif stress_index < STRESS_INDEX_RELAXATION_THRESHOLD:
        state += ", расслабление"
    return state
