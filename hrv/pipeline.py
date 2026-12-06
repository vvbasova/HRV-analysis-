"""Coordinate preprocessing, analysis, visualization and reporting."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import nolds
import numpy as np
import pandas as pd

from hrv.cli import parse_args
from hrv.config import (
    MIN_ANALYSIS_INTERVALS,
    MIN_NONLINEAR_INTERVALS,
)
from hrv.logging_config import analysis_logging
from hrv.metrics import (
    build_histogram,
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

logger = logging.getLogger(__name__)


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

    counts, edges = build_histogram(intervals)
    save_histogram(counts, edges, output_dir / f"hrv_hist_{subject}.png")
    histogram_metrics = calculate_histogram_metrics(intervals, counts, edges)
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

    frequencies, power = calculate_spectrum(interpolated_intervals)
    save_spectrum(frequencies, power, output_dir / f"hrv_spectrum_{subject}.png")
    band_powers = calculate_band_powers(frequencies, power)
    print_band_powers(band_powers)

    hurst_index = float("nan")
    dfa_exponent = float("nan")
    if intervals.size >= MIN_NONLINEAR_INTERVALS and intervals.min() != intervals.max():
        try:
            hurst_index = float(nolds.hurst_rs(intervals, fit="poly"))
        except (ValueError, np.linalg.LinAlgError) as error:
            logger.warning("%s: не удалось рассчитать индекс Херста: %s", subject, error)
        try:
            dfa_exponent = float(nolds.dfa(intervals, fit_trend="poly", fit_exp="poly"))
        except (ValueError, np.linalg.LinAlgError) as error:
            logger.warning("%s: не удалось рассчитать DFA: %s", subject, error)
    else:
        logger.warning(
            "%s: нелинейные показатели не определены: короткий или постоянный ряд", subject
        )
    print("Индекс Херста: ", np.round(hurst_index, 2))
    print("Показатель флуктуации a", np.round(dfa_exponent, 2))
    if not np.isfinite(histogram_metrics.stress_index):
        logger.warning("%s: индекс напряжения не определён", subject)
    if not np.isfinite(autocorrelation[1]):
        logger.warning("%s: автокорреляция не определена", subject)
    if band_powers.hf == 0:
        logger.warning("%s: HF равна нулю; LF/HF не определено", subject)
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


def run_analysis(input_dir: Path, output_dir: Path, project_root: Path) -> None:
    """Process available recordings and save the summary.

    Args:
        input_dir: Directory containing subject CSV files.
        output_dir: Destination for analysis results.
        project_root: Base directory for display paths.
    """
    results: list[SubjectResult] = []
    input_files = sorted(input_dir.glob("subject_*.csv"))
    logger.info("Начало анализа: найдено файлов: %d", len(input_files))
    if not input_files:
        logger.error("Входные файлы не найдены: %s", input_dir)

    for file_path in input_files:
        display_path = (
            f"./{file_path.relative_to(project_root).as_posix()}"
            if file_path.is_relative_to(project_root)
            else file_path.as_posix()
        )
        print("=====", display_path, "=====")
        logger.info("Обработка %s", file_path.name)
        try:
            raw_intervals = load_intervals(file_path)
        except (OSError, ValueError) as error:
            logger.error("Не удалось прочитать файл %s: %s", display_path, error)
            continue
        intervals = preprocess_intervals(raw_intervals)
        if intervals.size < MIN_ANALYSIS_INTERVALS:
            logger.warning("Пропуск %s: недостаточно интервалов после фильтрации", display_path)
            continue
        results.append(analyze_subject(file_path.stem, intervals, output_dir))
        logger.info(
            "%s: анализ завершён; сохранено интервалов: %d из %d",
            file_path.name,
            intervals.size,
            raw_intervals.size,
        )

    if not results:
        logger.critical("Нет успешно обработанных испытуемых")
    save_summary(results, output_dir / "hrv_summary.csv")
    logger.info("Итог: обработано %d, пропущено %d", len(results), len(input_files) - len(results))


def main(argv: list[str] | None = None) -> None:
    """Parse options, configure logging and run the analysis.

    Args:
        argv: Explicit arguments, or None to read the command line.
    """
    matplotlib.use("Agg")
    project_root = Path(__file__).resolve().parent.parent
    args = parse_args(project_root, argv)
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with analysis_logging(logger, output_dir / "hrv_analysis.log", level=args.log_level):
        try:
            run_analysis(input_dir, output_dir, project_root)
        except Exception:
            logger.critical("Анализ прерван непредвиденной ошибкой", exc_info=True)
            raise
