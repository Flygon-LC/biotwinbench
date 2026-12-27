"""Transport linked changes or masked levels between paired metabolic panels."""

from dataclasses import dataclass

import numpy as np

PENALTIES = 10.0 ** np.arange(-4, 3)


def calibrate(x):
    """Cohort-specific starting scales, never requiring a follow-up panel."""
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        raise ValueError("Expected six baseline measurements, age and sex")
    scale = x.std(0)
    if min(scale) < 1e-10:
        raise ValueError("Constant channel")
    return (x - x.mean(0)) / scale, scale[:6]


def prepare(x, y, hide):
    z, s = calibrate(x)
    if y.shape != (len(x), 6) or not np.isfinite(y).all():
        raise ValueError("Incomplete outcomes")
    return z, (y - (x[:, :6].mean(0) if hide else x[:, :6])) / s


def features(x, quad):
    if not quad:
        return x
    i, j = np.triu_indices(x.shape[1])
    return np.c_[x, x[:, i] * x[:, j]]


@dataclass
class Regression:
    cols: tuple
    quad: bool
    center: np.ndarray
    scale: np.ndarray
    offset: float
    weights: np.ndarray

    def project(self, z):
        x = features(z[:, self.cols], self.quad)
        return self.offset + ((x - self.center) / self.scale) @ self.weights


def fit(z, y, cols, quad):
    a = features(z[:, cols], quad)
    center = a.mean(0)
    sd = a.std(0)
    sd[sd < 1e-10] = 1.0
    x = (a - center) / sd
    u, s, v = np.linalg.svd(x, full_matrices=False)
    w = v.T @ (
        (s * (u.T @ (y - y.mean())))[:, None] / (s[:, None] ** 2 + len(y) * PENALTIES)
    )
    return Regression(cols, quad, center, sd, float(y.mean()), w)


class Forecaster:
    """Reuse source folds, with separate penalty selection for every predictor set."""

    def __init__(self, x, y, hide, demographics=True):
        self.demographics = demographics
        self.hidden = hide
        self.z, self.outcomes = prepare(x, y, hide)
        self.cache = {}
        self.folds = []
        order = np.random.default_rng(291).permutation(len(x))
        for iv in np.array_split(order, 5):
            tr = np.ones(len(x), bool)
            tr[iv] = False
            a, b = prepare(x[tr], y[tr], hide)
            mu = x[tr].mean(0)
            sd = x[tr].std(0)
            v = (x[iv] - mu) / sd
            target = (y[iv] - (mu[:6] if hide else x[iv, :6])) / sd[:6]
            self.folds.append((a, b, v, target))

    def model(self, j, channels, quad=False):
        cols = tuple(sorted(set(channels))) + ((6, 7) if self.demographics else ())
        if (
            not 0 <= j < 6
            or (self.hidden and j in cols)
            or any(not 0 <= k < 6 for k in channels)
        ):
            raise ValueError("Invalid predictors")
        key = (j, cols, quad)
        if key not in self.cache:
            losses = np.zeros(len(PENALTIES))
            for a, b, v, t in self.folds:
                pred = fit(a, b[:, j], cols, quad).project(v)
                losses += ((pred - t[:, j, None]) ** 2).sum(0)
            result = fit(self.z, self.outcomes[:, j], cols, quad)
            result.weights = result.weights[:, losses.argmin()]
            self.cache[key] = result
        return self.cache[key]


def separate(initial, later, base, link):
    """Pointwise identity for two forecasts scored against either visit."""
    static = (initial - base) ** 2 - (initial - link) ** 2
    temporal = 2 * (later - initial) * (link - base)
    total = (later - base) ** 2 - (later - link) ** 2
    np.testing.assert_allclose(static + temporal, total, rtol=1e-10, atol=1e-10)
    return {"starting": static, "change": temporal, "total": total}
