"""Age-specific displacement and personal deviation in log measurement units."""

from dataclasses import dataclass

import numpy as np


def slope(panel):
    a = np.asarray(panel, float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Expected two visits")
    x, y = (a - a.mean(0)).T
    if x @ x < 1e-12:
        raise ValueError("Constant starting readings")
    return float(x @ y / (x @ x))


@dataclass(frozen=True)
class Infant:
    early: float
    later: float
    memory: float

    def __post_init__(self):
        if not np.isfinite([self.early, self.later, self.memory]).all():
            raise ValueError("Nonfinite coefficients")

    def predict(self, history, *, until_term=False, after_term=False):
        """Forecast log length. Supply a full group of baseline histories only.

        A vector represents one reading per person. Two columns represent birth
        and term-equivalent age. No missing measurements are accepted here.
        """
        z = np.asarray(history, float)
        if z.ndim == 2 and z.shape[1] == 2 and after_term:
            z = (z[:, 0] + self.early + z[:, 1]) / 2
        if (
            z.ndim != 1
            or z.size == 0
            or not np.isfinite(z).all()
            or (until_term and after_term)
        ):
            raise ValueError("Incompatible visits")
        center = z.mean()
        step = (0 if after_term else self.early) + (0 if until_term else self.later)
        return center + step + self.memory * (z - center)
