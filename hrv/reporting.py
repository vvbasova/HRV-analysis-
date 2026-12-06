"""Present calculated metrics and save the summary CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hrv.metrics import safe_ratio
from hrv.models import BandPowers, HistogramMetrics, SubjectResult, TimeMetrics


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
    print("Высокочастотный диапазон: ", np.round(safe_ratio(powers.hf, powers.total), 2))
    print("Низкочастотный диапазон: ", np.round(safe_ratio(powers.lf, powers.total), 2))
    print("Очень низкочастотный диапазон: ", np.round(safe_ratio(powers.vlf, powers.total), 2))
    print("Ультра низкочастотный компонент: ", np.round(safe_ratio(powers.ulf, powers.total), 2))
    print("Индекс централизации: ", np.round(safe_ratio(powers.vlf + powers.lf, powers.hf), 2))
    print(
        "Индекс вагосимпатического взаимодействия: ", np.round(safe_ratio(powers.lf, powers.hf), 2)
    )
    print(
        "Индекс активации подкорковых нервных центров: ",
        np.round(safe_ratio(powers.lf, powers.vlf), 2),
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
