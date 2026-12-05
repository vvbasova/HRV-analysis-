"""Verify Poincare metrics and plotting geometry."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from hrv.metrics import calculate_poincare_metrics
from hrv.visualization import save_poincare


@pytest.mark.parametrize(
    ("values", "sd1", "sd2"),
    [
        ([800.0, 900.0, 800.0], 100.0, 0.0),
        ([800.0, 900.0, 1000.0], 0.0, 100.0),
        ([800.0, 800.0, 800.0], 0.0, 0.0),
    ],
)
def test_directional_deviations(values: list[float], sd1: float, sd2: float) -> None:
    """Match hand-calculated parallel, perpendicular and constant pairs."""
    rr = np.asarray(values, dtype=np.float64)
    result = calculate_poincare_metrics(rr[:-1], rr[1:])
    assert result.sd1 == pytest.approx(sd1, abs=1e-12)
    assert result.sd2 == pytest.approx(sd2, abs=1e-12)
    assert result.center_x == pytest.approx((values[0] + values[1]) / 2)
    assert result.center_y == pytest.approx((values[1] + values[2]) / 2)


def test_insufficient_pairs() -> None:
    """Reject one pair because sample standard deviations are undefined."""
    with pytest.raises(ValueError):
        calculate_poincare_metrics(np.array([800.0]), np.array([900.0]))


def test_plot_geometry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Display all pairs with equal axis scales and a data-derived ellipse."""
    rr = np.linspace(300.0, 2000.0, 350)
    expected = calculate_poincare_metrics(rr[:-1], rr[1:])
    original_savefig = Figure.savefig

    def check_figure(figure: Figure, path: Path) -> None:
        axes = figure.axes[0]
        assert len(axes.collections[0].get_offsets()) == rr.size - 1
        assert axes.get_xlim() == axes.get_ylim()
        assert axes.get_aspect() == 1.0
        assert axes.get_xlim()[0] <= rr.min()
        assert axes.get_xlim()[1] >= rr.max()
        ellipse = axes.patches[0]

        assert isinstance(ellipse, Ellipse)
        assert ellipse.center == pytest.approx((expected.center_x, expected.center_y))
        assert ellipse.width == pytest.approx(2 * expected.sd2)
        assert ellipse.height == pytest.approx(2 * expected.sd1)
        original_savefig(figure, path)

    monkeypatch.setattr(Figure, "savefig", check_figure)
    monkeypatch.setattr("hrv.visualization.DEFAULT_FIGURE_SIZE", (3, 3))
    path = tmp_path / "poincare.png"
    save_poincare(pd.Series(rr), path)
    assert path.stat().st_size > 0
