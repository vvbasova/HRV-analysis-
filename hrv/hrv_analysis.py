"""Analyze heart rate variability from RR unterval recordings."""

import math

import matplotlib
import matplotlib.pyplot as plt
import nolds
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline

matplotlib.use("Agg")

input_files = [
    "./hrv/data/subject_01.csv",
    "./hrv/data/subject_02.csv",
    "./hrv/data/subject_03.csv",
    "./hrv/data/subject_04.csv",
]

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

subject_names = []
mean_intervals = []
sdnn_values = []
rmssd_values = []
stress_indices = []
lf_hf_ratios = []
hurst_indices = []
subject_states = []

for file_path in input_files:
    print("=====", file_path, "=====")
    try:
        raw_intervals = pd.read_csv(file_path, header=None)[0]
    except:
        print("Не удалось прочитать файл", file_path)
        continue
    print("Прочитано интервалов: ", raw_intervals.size)

    valid_intervals = []
    for interval in raw_intervals:
        if MIN_INTERVAL_MS <= interval <= MAX_INTERVAL_MS:
            valid_intervals.append(interval)
    print("Удалено выбросов: ", raw_intervals.size - len(valid_intervals))

    filtered_intervals = [valid_intervals[0]]
    for index in range(1, len(valid_intervals)):
        if (
            abs(valid_intervals[index] - filtered_intervals[-1]) / filtered_intervals[-1]
            < MAX_RELATIVE_INTERVAL_CHANGE
        ):
            filtered_intervals.append(valid_intervals[index])
    print("Удалено экстрасистол: ", len(valid_intervals) - len(filtered_intervals))

    intervals_df = pd.DataFrame(filtered_intervals)

    mean_interval = intervals_df[0].mean()
    print("Среднее значение: ", np.round(mean_interval, 2))

    sdnn = 0.0
    for interval in intervals_df[0]:
        sdnn += math.pow(interval - mean_interval, 2)

    sdnn = math.sqrt(sdnn / (intervals_df[0].size - 1))
    print("Среднеквадратическое отклонение SDNN: ", np.round(sdnn, 2))

    cv = sdnn / mean_interval * 100
    print("Коэффициент вариации: ", np.round(cv, 2), "%")

    rmssd = 0.0
    for index in range(intervals_df[0].size - 1):
        rmssd += math.pow(intervals_df[0][index] - intervals_df[0][index + 1], 2)

    rmssd = math.sqrt(rmssd / (intervals_df[0].size - 1))
    print("среднеквадратическая разностная характеристика RMSSD: ", np.round(rmssd, 2))

    plt.figure(figsize=DEFAULT_FIGURE_SIZE)
    histogram_data = plt.hist(
        intervals_df[0],
        bins=range(HISTOGRAM_START_MS, HISTOGRAM_STOP_MS, HISTOGRAM_BIN_WIDTH_MS),
    )
    plt.savefig("output/hrv_hist_" + file_path[-14:-4] + ".png")
    plt.close()

    mode_amplitude = max(histogram_data[0]) / intervals_df[0].size * 100
    print("Амплитуда моды: ", np.round(mode_amplitude, 4))

    mode_interval = FIXED_MODE_INTERVAL_MS
    print("Мода: ", mode_interval)

    variation_range = 0

    for bin_count in histogram_data[0]:
        if bin_count != 0:
            variation_range += HISTOGRAM_BIN_WIDTH_MS

    print("Вариационный размах: ", np.round(variation_range, 2))

    stress_index = mode_amplitude / (2 * mode_interval * variation_range) * STRESS_INDEX_SCALE
    print("Индекс напряжения регуляторных систем: ", np.round(stress_index, 2))

    _figure, acf_axes = plt.subplots(1, figsize=ACF_FIGURE_SIZE)
    centered_intervals = intervals_df[0] - intervals_df[0].mean()
    autocorrelation = np.correlate(centered_intervals, centered_intervals, mode="full")[
        centered_intervals.size - 1 :
    ] / np.sum(centered_intervals**2)
    acf_axes.stem(range(ACF_LAG_COUNT), autocorrelation[:ACF_LAG_COUNT])
    plt.savefig("output/hrv_acf_" + file_path[-14:-4] + ".png")
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(autocorrelation[1], 2))

    current_intervals = intervals_df.iloc[: POINCARE_INTERVAL_COUNT - 1]
    next_intervals = intervals_df.iloc[1:POINCARE_INTERVAL_COUNT]

    plt.figure(figsize=DEFAULT_FIGURE_SIZE)
    plt.xlim(POINCARE_AXIS_MIN_MS, POINCARE_AXIS_MAX_MS)
    plt.ylim(POINCARE_AXIS_MIN_MS, POINCARE_AXIS_MAX_MS)
    plt.scatter(current_intervals, next_intervals)

    diagonal_x = range(POINCARE_AXIS_MIN_MS, POINCARE_AXIS_MAX_MS)
    diagonal_y = range(POINCARE_AXIS_MIN_MS, POINCARE_AXIS_MAX_MS)
    plt.plot(diagonal_x, diagonal_y)

    poincare_axes = plt.gca()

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

    poincare_axes.add_patch(ellipse)
    plt.savefig("output/hrv_scatter_" + file_path[-14:-4] + ".png")
    plt.close()

    rr_intervals = intervals_df[0]

    timestamps: list[float] = []
    current_timestamp_ms = 0

    for rr_interval in rr_intervals:
        timestamps.append(current_timestamp_ms / MILLISECONDS_PER_SECOND)
        current_timestamp_ms += rr_interval

    plt.figure(figsize=DEFAULT_FIGURE_SIZE)
    plt.scatter(timestamps, rr_intervals)
    plt.plot(timestamps, rr_intervals)
    plt.title("Кардиоритмограмма")
    plt.savefig("output/hrv_rhythmogram_" + file_path[-14:-4] + ".png")
    plt.close()

    interpolated_timestamps = np.arange(0, timestamps[-1], INTERPOLATION_STEP_SECONDS)

    spline = CubicSpline(timestamps, rr_intervals)
    interpolated_intervals = spline(interpolated_timestamps)

    plt.figure(figsize=DEFAULT_FIGURE_SIZE)
    plt.plot(interpolated_timestamps, interpolated_intervals)
    plt.scatter(interpolated_timestamps, interpolated_intervals)
    plt.title("Пульсограмма")
    plt.savefig("output/hrv_pulsogram_" + file_path[-14:-4] + ".png")
    plt.close()

    fft_values = np.fft.fft((rr_intervals - rr_intervals.mean()) / rr_intervals.max())
    frequencies = np.fft.fftfreq(rr_intervals.shape[-1])

    nonnegative_frequencies = frequencies[: len(frequencies) // 2]
    nonnegative_fft_values = fft_values[: len(fft_values) // 2]

    one_sided_power = 2 * np.abs(np.power(nonnegative_fft_values, 2))

    plt.figure(figsize=DEFAULT_FIGURE_SIZE)
    plt.plot(nonnegative_frequencies, one_sided_power)
    plt.savefig("output/hrv_spectrum_" + file_path[-14:-4] + ".png")
    plt.close()

    spectral_power = np.abs(np.power(fft_values, 2))

    hf_power = 0.0
    for index in range(len(frequencies)):
        if LF_UPPER_BOUND <= frequencies[index] < HF_UPPER_BOUND:
            hf_power += spectral_power[index]

    lf_power = 0.0
    for index in range(len(frequencies)):
        if VLF_UPPER_BOUND <= frequencies[index] < LF_UPPER_BOUND:
            lf_power += spectral_power[index]

    vlf_power = 0.0
    for index in range(len(frequencies)):
        if ULF_UPPER_BOUND <= frequencies[index] < VLF_UPPER_BOUND:
            vlf_power += spectral_power[index]

    ulf_power = 0.0
    for index in range(len(frequencies)):
        if 0 <= frequencies[index] <= ULF_UPPER_BOUND:
            ulf_power += spectral_power[index]

    total_power = hf_power + lf_power + vlf_power + ulf_power
    print(np.round(total_power, 2))

    print("Высокочастотный диапазон: ", np.round(hf_power / total_power, 2))
    print("Низкочастотный диапазон: ", np.round(lf_power / total_power, 2))
    print("Очень низкочастотный диапазон: ", np.round(vlf_power / total_power, 2))
    print("Ультра низкочастотный компонент: ", np.round(ulf_power / total_power, 2))

    print("Индекс централизации: ", np.round((vlf_power + lf_power) / hf_power, 2))
    print("Индекс вагосимпатического взаимодействия: ", np.round(lf_power / hf_power, 2))
    print("Индекс активации подкорковых нервных центров: ", np.round(lf_power / vlf_power, 2))

    hurst_index = nolds.hurst_rs(intervals_df[0])
    print("Индекс Херста: ", np.round(hurst_index, 2))

    dfa_exponent = nolds.dfa(intervals_df[0])

    print("Показатель флуктуации a", np.round(dfa_exponent, 2))

    if sdnn < SDNN_LOW_THRESHOLD_MS:
        subject_state = "сниженная вариабельность"
    elif sdnn < SDNN_HIGH_THRESHOLD_MS:
        subject_state = "нормальная вариабельность"
    else:
        subject_state = "повышенная вариабельность"

    if stress_index > STRESS_INDEX_TENSION_THRESHOLD:
        subject_state = subject_state + ", напряжение"
    elif stress_index < STRESS_INDEX_RELAXATION_THRESHOLD:
        subject_state = subject_state + ", расслабление"
    print("Состояние: ", subject_state)

    subject_names.append(file_path[-14:-4])
    mean_intervals.append(np.round(mean_interval, 2))
    sdnn_values.append(np.round(sdnn, 2))
    rmssd_values.append(np.round(rmssd, 2))
    stress_indices.append(np.round(stress_index, 2))
    lf_hf_ratios.append(np.round(lf_power / hf_power, 2))
    hurst_indices.append(np.round(hurst_index, 2))
    subject_states.append(subject_state)

summary_df = pd.DataFrame(
    {
        "subject": subject_names,
        "mean": mean_intervals,
        "sdnn": sdnn_values,
        "rmssd": rmssd_values,
        "stress_index": stress_indices,
        "lf_hf": lf_hf_ratios,
        "hurst": hurst_indices,
        "state": subject_states,
    }
)
summary_df.to_csv("output/hrv_summary.csv", index=False)
print("=====  Сводка  =====")
print(summary_df.to_string())
