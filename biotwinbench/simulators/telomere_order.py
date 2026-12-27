"""Relative length of shared ends in a specified parent-child pair."""

from dataclasses import dataclass

import numpy as np


def standardized_ranks(values):
    """Centered midranks with unit population variance within a shared set."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all() or v.size < 2 or np.ptp(v) == 0:
        raise ValueError("Expected varying finite measurements")
    rank = np.sign(v[:, None] - v).sum(axis=1)
    return rank / rank.std()


@dataclass(frozen=True)
class OrderModel:
    slope: float

    def __post_init__(self):
        if not -1 <= self.slope <= 1:
            raise ValueError("Expected a correlation")

    @classmethod
    def fit(cls, studies):
        estimates = []
        for parent, child in studies:
            x, y = map(standardized_ranks, (parent, child))
            if x.shape != y.shape:
                raise ValueError("Unmatched lengths")
            estimates.append(np.mean(x * y))
        if not estimates:
            raise ValueError("Missing development studies")
        return cls(float(np.clip(np.mean(estimates), -1, 1)))

    def step(self, parent, *, parent_carrier, child_carrier):
        """Conditional estimate on the standardized rank scale, allowing ties."""
        if not all(type(flag) is bool for flag in (parent_carrier, child_carrier)):
            raise ValueError("Both published status labels required")
        x = standardized_ranks(parent)
        if parent_carrier and child_carrier:
            return np.zeros_like(x)
        return self.slope * x
