"""Data models and shared array types for HRV analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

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
    """Store histogram metrics with mode and range in milliseconds."""

    mode_amplitude: float
    mode_interval: float
    variation_range: float
    stress_index: float


@dataclass(frozen=True)
class PoincareMetrics:
    """Store the centroid and directional sample deviations in milliseconds."""

    center_x: float
    center_y: float
    sd1: float
    sd2: float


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
