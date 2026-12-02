"""Compute HRV metrics using the existing analysis algorithms."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from hrv.config import (
    FIXED_MODE_INTERVAL_MS,
    HF_UPPER_BOUND,
    HISTOGRAM_BIN_WIDTH_MS,
    INTERPOLATION_STEP_SECONDS,
    LF_UPPER_BOUND,
    MILLISECONDS_PER_SECOND,
    SDNN_HIGH_THRESHOLD_MS,
    SDNN_LOW_THRESHOLD_MS,
    STRESS_INDEX_RELAXATION_THRESHOLD,
    STRESS_INDEX_SCALE,
    STRESS_INDEX_TENSION_THRESHOLD,
    ULF_UPPER_BOUND,
    VLF_UPPER_BOUND,
)
from hrv.models import BandPowers, FloatArray, HistogramMetrics, TimeMetrics


def calculate_time_metrics(intervals: pd.Series[float]) -> TimeMetrics:
    """Calculate mean, sample SDNN, coefficient of variation and RMSSD.

    Args:
        intervals: Filtered RR intervals with at least two observations.

    Returns:
        Time-domain metrics, without rounding.
    """
    mean_interval = intervals.mean()
    sdnn = 0.0
    for interval in intervals:
        sdnn += math.pow(interval - mean_interval, 2)
    sdnn = math.sqrt(sdnn / (intervals.size - 1))
    cv = sdnn / mean_interval * 100
    rmssd = 0.0
    for index in range(intervals.size - 1):
        rmssd += math.pow(intervals.iloc[index] - intervals.iloc[index + 1], 2)
    rmssd = math.sqrt(rmssd / (intervals.size - 1))
    return TimeMetrics(float(mean_interval), sdnn, cv, rmssd)


def calculate_histogram_metrics(counts: FloatArray, interval_count: int) -> HistogramMetrics:
    """Calculate stress metrics using the original histogram formulas.

    Args:
        counts: Number of observations in each histogram bin.
        interval_count: Total number of filtered intervals.

    Returns:
        Histogram-based metrics, including the fixed legacy mode.
    """
    mode_amplitude = max(counts) / interval_count * 100
    variation_range = int(np.count_nonzero(counts)) * HISTOGRAM_BIN_WIDTH_MS
    stress_index = (
        mode_amplitude / (2 * FIXED_MODE_INTERVAL_MS * variation_range) * STRESS_INDEX_SCALE
    )
    return HistogramMetrics(mode_amplitude, FIXED_MODE_INTERVAL_MS, variation_range, stress_index)


def calculate_autocorrelation(intervals: pd.Series[float]) -> FloatArray:
    """Compute the normalized autocorrelation at nonnegative lags.

    Args:
        intervals: Filtered RR intervals.

    Returns:
        Autocorrelation values starting at lag zero.
    """
    centered_intervals = intervals - intervals.mean()
    autocorrelation = np.correlate(centered_intervals, centered_intervals, mode="full")[
        centered_intervals.size - 1 :
    ] / np.sum(centered_intervals**2)
    return np.asarray(autocorrelation, dtype=np.float64)


def calculate_timestamps(intervals: pd.Series[float]) -> list[float]:
    """Calculate the start time of each RR interval in seconds.

    Args:
        intervals: Filtered RR intervals in milliseconds.

    Returns:
        Elapsed times starting at zero.
    """
    timestamps: list[float] = []
    current_timestamp_ms = 0.0
    for interval in intervals:
        timestamps.append(current_timestamp_ms / MILLISECONDS_PER_SECOND)
        current_timestamp_ms += interval
    return timestamps


def interpolate_intervals(
    timestamps: list[float], intervals: pd.Series[float]
) -> tuple[FloatArray, FloatArray]:
    """Resample the RR series on the original regular time grid.

    Args:
        timestamps: Start times in seconds.
        intervals: Corresponding RR intervals.

    Returns:
        Regular timestamps and cubic spline values.
    """
    regular_timestamps = np.arange(0, timestamps[-1], INTERPOLATION_STEP_SECONDS)
    spline = CubicSpline(timestamps, intervals)
    return regular_timestamps, spline(regular_timestamps)


def calculate_spectrum(intervals: pd.Series[float]) -> tuple[FloatArray, NDArray[np.complex128]]:
    """Compute the legacy FFT on the original sequence of RR intervals.

    Args:
        intervals: Filtered RR intervals.

    Returns:
        Frequencies in cycles per sample and complex FFT coefficients.
    """
    fft_values = np.fft.fft((intervals - intervals.mean()) / intervals.max())
    frequencies = np.fft.fftfreq(intervals.size)
    return frequencies, fft_values


def calculate_band_power(
    frequencies: FloatArray,
    power: FloatArray,
    lower: float,
    upper: float,
    *,
    include_upper: bool = False,
) -> float:
    """Sum spectral power in one frequency band in the original order.

    Args:
        frequencies: Frequency for each spectral coefficient.
        power: Power of each coefficient.
        lower: Inclusive lower frequency bound.
        upper: Upper frequency bound.
        include_upper: Whether the upper bound is inclusive.

    Returns:
        Summed power within the selected band.
    """
    band_power = np.float64(0.0)
    for frequency, coefficient_power in zip(frequencies, power, strict=True):
        if lower <= frequency < upper or (include_upper and frequency == upper):
            band_power += coefficient_power
    return band_power


def calculate_band_powers(
    frequencies: FloatArray, fft_values: NDArray[np.complex128]
) -> BandPowers:
    """Calculate powers for the four original frequency bands.

    Args:
        frequencies: FFT frequencies in cycles per sample.
        fft_values: Complex FFT coefficients.

    Returns:
        HF, LF, VLF and ULF powers using legacy boundaries.
    """
    power = np.abs(np.power(fft_values, 2))
    return BandPowers(
        hf=calculate_band_power(frequencies, power, LF_UPPER_BOUND, HF_UPPER_BOUND),
        lf=calculate_band_power(frequencies, power, VLF_UPPER_BOUND, LF_UPPER_BOUND),
        vlf=calculate_band_power(frequencies, power, ULF_UPPER_BOUND, VLF_UPPER_BOUND),
        ulf=calculate_band_power(frequencies, power, 0, ULF_UPPER_BOUND, include_upper=True),
    )


def classify_state(sdnn: float, stress_index: float) -> str:
    """Apply the original rule-based classification.

    Args:
        sdnn: Sample standard deviation of RR intervals.
        stress_index: Legacy stress index.

    Returns:
        Original Russian state description.
    """
    if sdnn < SDNN_LOW_THRESHOLD_MS:
        state = "сниженная вариабельность"
    elif sdnn < SDNN_HIGH_THRESHOLD_MS:
        state = "нормальная вариабельность"
    else:
        state = "повышенная вариабельность"
    if stress_index > STRESS_INDEX_TENSION_THRESHOLD:
        state += ", напряжение"
    elif stress_index < STRESS_INDEX_RELAXATION_THRESHOLD:
        state += ", расслабление"
    return state
