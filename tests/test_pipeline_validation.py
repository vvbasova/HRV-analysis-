"""Verify batch continuation and partial results for short recordings."""

import logging
from pathlib import Path

import pandas as pd
import pytest

from hrv import pipeline


def test_invalid_subjects_do_not_stop_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip invalid subjects while retaining results for a valid constant series."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "subject_01.csv").write_text("abc\n", encoding="utf-8")
    (data_dir / "subject_02.csv").write_text("100\n3000\n", encoding="utf-8")
    (data_dir / "subject_03.csv").write_text("800\n", encoding="utf-8")
    (data_dir / "subject_04.csv").write_text("800\n800\n", encoding="utf-8")
    monkeypatch.setattr(pipeline, "__file__", str(tmp_path / "hrv" / "pipeline.py"))
    monkeypatch.setattr("hrv.visualization.ACF_FIGURE_SIZE", (3, 2))
    monkeypatch.setattr("hrv.visualization.DEFAULT_FIGURE_SIZE", (3, 2))
    pipeline.main([])
    summary = pd.read_csv(tmp_path / "output" / "hrv_summary.csv")
    assert summary["subject"].tolist() == ["subject_04"]
    assert summary["mean"].tolist() == [800.0]
    assert summary["sdnn"].tolist() == [0.0]
    assert summary["lf_hf"].isna().all()
    assert summary["hurst"].isna().all()
    log = (tmp_path / "output" / "hrv_analysis.log").read_text(encoding="utf-8")
    assert "ERROR" in log
    assert "WARNING" in log
    assert "обработано 1, пропущено 3" in log


def test_no_input_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Write a header-only report and explicitly announce missing inputs."""
    monkeypatch.setattr(pipeline, "__file__", str(tmp_path / "hrv" / "pipeline.py"))
    pipeline.main([])
    summary = pd.read_csv(tmp_path / "output" / "hrv_summary.csv")
    assert summary.empty
    assert "Входные файлы не найдены" in caplog.text
    assert any(record.levelno == logging.CRITICAL for record in caplog.records)
    assert "Нет успешно обработанных испытуемых" in (
        tmp_path / "output" / "hrv_analysis.log"
    ).read_text(encoding="utf-8")
