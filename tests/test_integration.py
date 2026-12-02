"""Test the interaction of filtering, calculations and CSV reporting."""

from pathlib import Path

import pandas as pd
import pytest

from hrv.metrics import calculate_time_metrics, classify_state
from hrv.models import SubjectResult
from hrv.preprocessing import remove_artifacts, remove_outliers
from hrv.reporting import save_summary


def test_filter_calculate_and_report(tmp_path: Path) -> None:
    """Carry a small input CSV through filtering, metrics and summary export."""
    input_path = tmp_path / "subject_test.csv"
    input_path.write_text("200\n800\n900\n1500\n1000\n2500\n", encoding="utf-8")
    raw_intervals = pd.read_csv(input_path, header=None)[0]
    intervals = remove_artifacts(remove_outliers(raw_intervals))
    assert intervals == [800.0, 900.0, 1000.0]
    metrics = calculate_time_metrics(pd.Series(intervals))
    result = SubjectResult(
        subject=input_path.stem,
        mean=metrics.mean,
        sdnn=metrics.sdnn,
        rmssd=metrics.rmssd,
        stress_index=32.0,
        lf_hf=1.0,
        hurst=0.5,
        state=classify_state(metrics.sdnn, 32.0),
    )
    output_path = tmp_path / "summary.csv"
    save_summary([result], output_path)
    summary = pd.read_csv(output_path)
    assert summary["subject"].tolist() == ["subject_test"]
    assert summary["mean"].tolist() == pytest.approx([900.0])
    assert summary["sdnn"].tolist() == pytest.approx([100.0])
    assert summary["rmssd"].tolist() == pytest.approx([100.0])
    assert summary["state"].tolist() == ["повышенная вариабельность"]
