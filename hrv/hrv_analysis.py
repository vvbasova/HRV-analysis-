"""Analyze heart rate variability from RR interval recordings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import nolds
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

MIN_INTERVAL_MS = 300
MAX_INTERVAL_MS = 2000
MAX_RELATIVE_INTERVAL_CHANGE = 0.2

HISTOGRAM_START_MS = 400
HISTOGRAM_STOP_MS = 1300
HISTOGRAM_BIN_WIDTH_MS = 50
FIXED_MODE_INTERVAL_MS = 975.0
STRESS_INDEX_SCALE = 1_000_000

DEFAULT_FIGURE_SIZE = (20, 8)
ACF_FIGURE_SIZE = (60, 30)
ACF_LAG_COUNT = 129
POINCARE_INTERVAL_COUNT = 300
POINCARE_AXIS_MIN_MS = 400
POINCARE_AXIS_MAX_MS = 1300
POINCARE_ELLIPSE_CENTER = (975.0, 975.0)
POINCARE_ELLIPSE_WIDTH = 300
POINCARE_ELLIPSE_HEIGHT = 110
POINCARE_ELLIPSE_ANGLE = 45
POINCARE_ELLIPSE_LINE_WIDTH = 3

MILLISECONDS_PER_SECOND = 1000
INTERPOLATION_STEP_SECONDS = 3

ULF_UPPER_BOUND = 0.015
VLF_UPPER_BOUND = 0.04
LF_UPPER_BOUND = 0.15
HF_UPPER_BOUND = 0.4

SDNN_LOW_THRESHOLD_MS = 70
SDNN_HIGH_THRESHOLD_MS = 100
STRESS_INDEX_RELAXATION_THRESHOLD = 30
STRESS_INDEX_TENSION_THRESHOLD = 35

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TimeMetrics:
    """Store time-domain metrics for a filtered RR series."""

    mean: float
    sdnn: float
    cv: float
    rmssd: float


@dataclass(frozen=True)
class HistogramMetrics:
    """Store histogram-based metrics using the legacy definitions."""

    mode_amplitude: float
    mode_interval: float
    variation_range: int
    stress_index: float


@dataclass(frozen=True)
class BandPowers:
    """Store spectral powers calculated using the legacy frequency bands."""

    hf: float
    lf: float
    vlf: float
    ulf: float

    @property
    def total(self) -> float:
        """Return the sum of the four band powers."""
        return self.hf + self.lf + self.vlf + self.ulf


@dataclass(frozen=True)
class SubjectResult:
    """Store the values required for one row of the summary report."""

    subject: str
    mean: float
    sdnn: float
    rmssd: float
    stress_index: float
    lf_hf: float
    hurst: float
    state: str

    def to_record(self) -> dict[str, str | float]:
        """Return a summary row rounded for presentation."""
        return {
            "subject": self.subject,
            "mean": np.round(self.mean, 2),
            "sdnn": np.round(self.sdnn, 2),
            "rmssd": np.round(self.rmssd, 2),
            "stress_index": np.round(self.stress_index, 2),
            "lf_hf": np.round(self.lf_hf, 2),
            "hurst": np.round(self.hurst, 2),
            "state": self.state,
        }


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

    autocorrelation = np.correlate(
        centered_intervals,
        centered_intervals,
        mode="full",
    )[centered_intervals.size - 1 :] / np.sum(centered_intervals**2)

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
    axes.stem(range(ACF_LAG_COUNT), autocorrelation[:ACF_LAG_COUNT])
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
    axes.scatter(
        intervals.iloc[: POINCARE_INTERVAL_COUNT - 1], intervals.iloc[1:POINCARE_INTERVAL_COUNT]
    )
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
    """Save the legacy one-sided spectrum.

    Args:
        frequencies: Frequencies to display.
        power: Corresponding spectral powers.
        output_path: Destination PNG file.
    """
    figure, axes = plt.subplots(figsize=DEFAULT_FIGURE_SIZE)
    axes.plot(frequencies, power)
    figure.savefig(output_path)
    plt.close(figure)


def print_time_metrics(metrics: TimeMetrics) -> None:
    """Print time-domain metrics in the original report format.

    Args:
        metrics: Calculated time-domain metrics.
    """
    print("Среднее значение: ", np.round(metrics.mean, 2))
    print("Среднеквадратическое отклонение SDNN: ", np.round(metrics.sdnn, 2))
    print("Коэффициент вариации: ", np.round(metrics.cv, 2), "%")
    print("среднеквадратическая разностная характеристика RMSSD: ", np.round(metrics.rmssd, 2))


def print_histogram_metrics(metrics: HistogramMetrics) -> None:
    """Print histogram metrics in the original report format.

    Args:
        metrics: Calculated histogram-based metrics.
    """
    print("Амплитуда моды: ", np.round(metrics.mode_amplitude, 4))
    print("Мода: ", metrics.mode_interval)
    print("Вариационный размах: ", np.round(metrics.variation_range, 2))
    print("Индекс напряжения регуляторных систем: ", np.round(metrics.stress_index, 2))


def print_band_powers(powers: BandPowers) -> None:
    """Print spectral metrics in the original report format.

    Args:
        powers: Calculated frequency band powers.
    """
    print(np.round(powers.total, 2))
    print("Высокочастотный диапазон: ", np.round(powers.hf / powers.total, 2))
    print("Низкочастотный диапазон: ", np.round(powers.lf / powers.total, 2))
    print("Очень низкочастотный диапазон: ", np.round(powers.vlf / powers.total, 2))
    print("Ультра низкочастотный компонент: ", np.round(powers.ulf / powers.total, 2))
    print("Индекс централизации: ", np.round((powers.vlf + powers.lf) / powers.hf, 2))
    print("Индекс вагосимпатического взаимодействия: ", np.round(powers.lf / powers.hf, 2))
    print("Индекс активации подкорковых нервных центров: ", np.round(powers.lf / powers.vlf, 2))


def preprocess_intervals(raw_intervals: pd.Series[float]) -> pd.Series[float]:
    """Coordinate filtering and report the number of removed intervals.

    Args:
        raw_intervals: Numeric intervals read from the input file.

    Returns:
        Filtered intervals with a fresh positional index.
    """
    print("Прочитано интервалов: ", raw_intervals.size)
    valid_intervals = remove_outliers(raw_intervals)
    print("Удалено выбросов: ", raw_intervals.size - len(valid_intervals))
    filtered_intervals = remove_artifacts(valid_intervals)
    print("Удалено экстрасистол: ", len(valid_intervals) - len(filtered_intervals))
    return pd.Series(filtered_intervals)


def analyze_subject(subject: str, intervals: pd.Series[float], output_dir: Path) -> SubjectResult:
    """Coordinate metric calculation, plotting and reporting for one subject.

    Args:
        subject: Identifier derived from the input filename.
        intervals: Filtered RR intervals.
        output_dir: Destination for generated plots.

    Returns:
        Unrounded metrics required by the summary report.
    """
    time_metrics = calculate_time_metrics(intervals)
    print_time_metrics(time_metrics)

    counts, edges = np.histogram(
        intervals, bins=range(HISTOGRAM_START_MS, HISTOGRAM_STOP_MS, HISTOGRAM_BIN_WIDTH_MS)
    )
    histogram_counts = counts.astype(np.float64)
    save_histogram(
        histogram_counts, edges.astype(np.float64), output_dir / f"hrv_hist_{subject}.png"
    )
    histogram_metrics = calculate_histogram_metrics(histogram_counts, intervals.size)
    print_histogram_metrics(histogram_metrics)

    autocorrelation = calculate_autocorrelation(intervals)
    save_autocorrelation(autocorrelation, output_dir / f"hrv_acf_{subject}.png")
    print("Автокорреляция, сдвиг 1: ", np.round(autocorrelation[1], 2))
    save_poincare(intervals, output_dir / f"hrv_scatter_{subject}.png")

    timestamps = calculate_timestamps(intervals)
    save_rhythmogram(timestamps, intervals, output_dir / f"hrv_rhythmogram_{subject}.png")
    regular_timestamps, interpolated_intervals = interpolate_intervals(timestamps, intervals)
    save_pulsogram(
        regular_timestamps, interpolated_intervals, output_dir / f"hrv_pulsogram_{subject}.png"
    )

    frequencies, fft_values = calculate_spectrum(intervals)
    half_size = len(frequencies) // 2
    one_sided_power = 2 * np.abs(np.power(fft_values[:half_size], 2))
    save_spectrum(
        frequencies[:half_size], one_sided_power, output_dir / f"hrv_spectrum_{subject}.png"
    )
    band_powers = calculate_band_powers(frequencies, fft_values)
    print_band_powers(band_powers)

    hurst_index = float(nolds.hurst_rs(intervals))
    print("Индекс Херста: ", np.round(hurst_index, 2))
    dfa_exponent = float(nolds.dfa(intervals))
    print("Показатель флуктуации a", np.round(dfa_exponent, 2))
    state = classify_state(time_metrics.sdnn, histogram_metrics.stress_index)
    print("Состояние: ", state)

    return SubjectResult(
        subject=subject,
        mean=time_metrics.mean,
        sdnn=time_metrics.sdnn,
        rmssd=time_metrics.rmssd,
        stress_index=histogram_metrics.stress_index,
        lf_hf=band_powers.lf / band_powers.hf,
        hurst=hurst_index,
        state=state,
    )


def save_summary(results: list[SubjectResult], output_path: Path) -> None:
    """Save the summary CSV and print the original tabular report.

    Args:
        results: Results of successfully analyzed subjects.
        output_path: Destination CSV file.
    """
    columns = ["subject", "mean", "sdnn", "rmssd", "stress_index", "lf_hf", "hurst", "state"]
    summary_df = pd.DataFrame([result.to_record() for result in results], columns=columns)
    summary_df.to_csv(output_path, index=False)
    print("=====  Сводка  =====")
    print(summary_df.to_string())


def main() -> None:
    """Discover input files, run the analysis and write the summary."""
    matplotlib.use("Agg")
    project_root = Path(__file__).resolve().parent.parent
    input_dir = project_root / "hrv" / "data"
    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[SubjectResult] = []

    for file_path in sorted(input_dir.glob("subject_*.csv")):
        display_path = f"./{file_path.relative_to(project_root).as_posix()}"
        print("=====", display_path, "=====")
        try:
            raw_intervals = pd.read_csv(file_path, header=None)[0]
        except (OSError, ValueError) as error:
            print(f"Не удалось прочитать файл {display_path}: {error}")
            continue
        intervals = preprocess_intervals(raw_intervals)
        results.append(analyze_subject(file_path.stem, intervals, output_dir))

    save_summary(results, output_dir / "hrv_summary.csv")


if __name__ == "__main__":
    main()
