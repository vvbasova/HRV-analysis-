"""Coordinate preprocessing, analysis, visualization and reporting."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import nolds
import numpy as np
import pandas as pd

from hrv.config import (
    HISTOGRAM_BIN_WIDTH_MS,
    HISTOGRAM_START_MS,
    HISTOGRAM_STOP_MS,
    MIN_ANALYSIS_INTERVALS,
    MIN_NONLINEAR_INTERVALS,
)
from hrv.metrics import (
    calculate_autocorrelation,
    calculate_band_powers,
    calculate_histogram_metrics,
    calculate_spectrum,
    calculate_time_metrics,
    calculate_timestamps,
    classify_state,
    interpolate_intervals,
    safe_ratio,
)
from hrv.models import SubjectResult
from hrv.preprocessing import load_intervals, remove_artifacts, remove_outliers
from hrv.reporting import (
    print_band_powers,
    print_histogram_metrics,
    print_time_metrics,
    save_summary,
)
from hrv.visualization import (
    save_autocorrelation,
    save_histogram,
    save_poincare,
    save_pulsogram,
    save_rhythmogram,
    save_spectrum,
)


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
    return pd.Series(filtered_intervals, dtype=float)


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

    hurst_index = float("nan")
    dfa_exponent = float("nan")
    if intervals.size >= MIN_NONLINEAR_INTERVALS and intervals.min() != intervals.max():
        try:
            hurst_index = float(nolds.hurst_rs(intervals))
        except (ValueError, np.linalg.LinAlgError) as error:
            print(f"Не удалось рассчитать индекс Херста: {error}")
        try:
            dfa_exponent = float(nolds.dfa(intervals))
        except (ValueError, np.linalg.LinAlgError) as error:
            print(f"Не удалось рассчитать DFA: {error}")
    else:
        print("Нелинейные показатели не определены: короткий или постоянный ряд")
    print("Индекс Херста: ", np.round(hurst_index, 2))
    print("Показатель флуктуации a", np.round(dfa_exponent, 2))
    state = classify_state(time_metrics.sdnn, histogram_metrics.stress_index)
    print("Состояние: ", state)

    return SubjectResult(
        subject=subject,
        mean=time_metrics.mean,
        sdnn=time_metrics.sdnn,
        rmssd=time_metrics.rmssd,
        stress_index=histogram_metrics.stress_index,
        lf_hf=safe_ratio(band_powers.lf, band_powers.hf),
        hurst=hurst_index,
        state=state,
    )


def main() -> None:
    """Discover input files, run the analysis and write the summary."""
    matplotlib.use("Agg")
    project_root = Path(__file__).resolve().parent.parent
    input_dir = project_root / "data"
    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[SubjectResult] = []

    input_files = sorted(input_dir.glob("subject_*.csv"))
    if not input_files:
        print(f"Входные файлы не найдены: {input_dir}")

    for file_path in input_files:
        display_path = f"./{file_path.relative_to(project_root).as_posix()}"
        print("=====", display_path, "=====")
        try:
            raw_intervals = load_intervals(file_path)
        except (OSError, ValueError) as error:
            print(f"Не удалось прочитать файл {display_path}: {error}")
            continue
        intervals = preprocess_intervals(raw_intervals)
        if intervals.size < MIN_ANALYSIS_INTERVALS:
            print(f"Пропуск {display_path}: недостаточно интервалов после фильтрации")
            continue
        results.append(analyze_subject(file_path.stem, intervals, output_dir))

    if not results:
        print("Нет успешно обработанных испытуемых")
    save_summary(results, output_dir / "hrv_summary.csv")
