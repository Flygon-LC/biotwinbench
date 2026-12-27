"""Forecast one TRF change rate from one earlier rate in a new cell line."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RateModel:
    """Least-squares transfer with an optional restriction on the slope."""

    input_mean: float
    output_mean: float
    slope: float
    lower: float = -float("inf")
    upper: float = float("inf")

    @classmethod
    def fit(cls, earlier, later, bounds=(0.0, 1.0), *, robust=False):
        """Supply only training lines. Optionally winsorize both training vectors."""
        x, y = np.asarray(earlier, float), np.asarray(later, float)
        if (
            x.ndim != 1
            or x.shape != y.shape
            or len(x) < 2
            or not np.isfinite([x, y]).all()
        ):
            raise ValueError("Expected at least two finite training pairs")
        if bounds is not None and not bounds[0] <= 0 <= bounds[1]:
            raise ValueError("Slope bounds must allow a constant prediction")
        lo, hi = -np.inf, np.inf
        if robust:
            lo, hi = np.quantile(x, [0.1, 0.9])
            x = x.clip(lo, hi)
            y = y.clip(*np.quantile(y, [0.1, 0.9]))
        dx = x - x.mean()
        slope = 0.0 if x.min() == x.max() else dx @ (y - y.mean()) / (dx @ dx)
        if bounds is not None:
            slope = np.clip(slope, *bounds)
        return cls(float(x.mean()), float(y.mean()), float(slope), float(lo), float(hi))

    def predict(self, earlier):
        x = np.asarray(earlier, float)
        if not np.isfinite(x).all():
            raise ValueError("A finite earlier measurement is required")
        return self.output_mean + self.slope * (
            x.clip(self.lower, self.upper) - self.input_mean
        )
