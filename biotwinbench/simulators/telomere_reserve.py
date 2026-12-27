"""Forecast additional population doublings from two early observations."""

from dataclasses import dataclass
from itertools import product

import numpy as np

PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
GRID = tuple(
    product(
        (0.0, 0.1, 0.2, 0.4, 0.8),
        (5, 10, 15, 20, 30, 40, 50, 60, 80, 120, 200),
        np.arange(1, 9) / 4,
    )
)


@dataclass(frozen=True)
class Prefix:
    age: float
    female: float
    passage: float
    first: tuple[float, float, float]  # day, cumulative doublings, telomere signal
    second: tuple[float, float, float]

    def design(self, dates):
        t0, d0, a = self.first
        t, d, b = self.second
        h = np.asarray(dates, float) - t
        if (
            h.ndim != 1
            or not h.size
            or not np.isfinite(h).all()
            or not np.isfinite(
                [self.age, self.female, self.passage, *self.first, *self.second]
            ).all()
            or min(a, b) <= 0
            or t <= t0
            or d < d0
            or min(h) <= 0
            or np.any(np.diff(h) <= 0)
        ):
            raise ValueError(
                "Expected two valid early visits and increasing future dates"
            )
        v = (d - d0) / (t - t0)
        fixed = np.array(
            [
                t - t0,
                t,
                d,
                self.passage,
                self.age,
                self.female,
                (np.log(a) + np.log(b)) / 2,
            ]
        )
        return np.column_stack([h, h * 0 + v, h * v, np.tile(fixed, (len(h), 1))])


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    donor: np.ndarray
    series: np.ndarray

    @classmethod
    def build(cls, records):
        """Each record holds a donor key, prefix, later dates and observed counts."""
        x, y, donor, series, weights = [], [], [], [], []
        keys, ids, counts = np.unique(
            [r[0] for r in records], return_inverse=True, return_counts=True
        )
        if not len(keys):
            raise ValueError("Empty panel")
        for i, (_, prefix, dates, observed) in enumerate(records):
            idx = ids[i]
            features = prefix.design(dates)
            target = np.asarray(observed, float) - prefix.second[1]
            n = len(features)
            if target.shape != (n,) or not np.isfinite(target).all():
                raise ValueError("Invalid follow-up counts")
            x.append(features)
            y.append(target)
            donor.extend([idx] * n)
            series.extend([i] * n)
            weights.extend([1 / (n * counts[idx] * len(keys))] * n)
        return cls(
            np.vstack(x),
            np.concatenate(y),
            np.array(weights),
            np.array(donor),
            np.array(series),
        )

    def select(self, mask):
        if not mask.any():
            raise ValueError("No donors left")
        return Panel(
            self.x[mask],
            self.y[mask],
            self.w[mask] / self.w[mask].sum(),
            self.donor[mask],
            self.series[mask],
        )

    def folds(self):
        for k in np.unique(self.donor):
            valid = self.donor == k
            yield self.select(~valid), self.select(valid), valid


def scale(train, test, w):
    center = w @ train
    sd = np.sqrt(w @ (train - center) ** 2)
    inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-10)
    return (train - center) * inv, (test - center) * inv


def capacity(x, z, parameters):
    """Evaluate the saturation curve. All dimensions may broadcast."""
    b, c, g = parameters
    r = c * np.exp(b * z)
    return -r * np.expm1(-g * x / r)


def calibrate(train):
    z, _ = scale(train.x[:, -1], train.x[:, -1], train.w)
    params = np.asarray(GRID).T[:, :, None]
    values = capacity(train.x[:, 2], z, params)
    losses = ((values - train.y) ** 2) @ train.w
    plain = np.argmin(np.where(params[0, :, 0] == 0, losses, np.inf))
    return GRID[plain], GRID[np.argmin(losses)]


def ridge_path(train, x, use_signal, quadratic, destination_weights=None):
    m = 10 if use_signal else 9
    a, b = scale(train.x[:, :m], x[:, :m], train.w)
    if use_signal and destination_weights is not None:
        b[:, -1] = scale(x[:, -1], x[:, -1], destination_weights)[0]
    if quadratic:
        i, j = np.triu_indices(m)
        a, b = scale(np.c_[a, a[:, i] * a[:, j]], np.c_[b, b[:, i] * b[:, j]], train.w)
    gram = (a.T * train.w) @ a
    intercept = train.w @ train.y
    rhs = a.T @ (train.w * (train.y - intercept))
    coeff = np.column_stack(
        [
            np.linalg.solve(gram + penalty * np.eye(len(rhs)), rhs)
            for penalty in PENALTIES
        ]
    )
    return intercept + b @ coeff


def tuned(train, x, use_signal, quadratic, destination_weights=None):
    if len(np.unique(train.donor)) < 3:
        raise ValueError("At least three training donors needed")
    errors = np.zeros(len(PENALTIES))
    for inner, valid, _ in train.folds():
        pred = ridge_path(inner, valid.x, use_signal, quadratic)
        errors += valid.w @ (pred - valid.y[:, None]) ** 2
    result = ridge_path(train, x, use_signal, quadratic, destination_weights)
    return result[:, np.argmin(errors)]


def predict(train, x, destination_weights=None, curves_only=False):
    """No outcome or visit order from the target series enters any prediction."""
    plain, linked = calibrate(train)
    signal = x[:, -1]
    if destination_weights is None:
        z = scale(train.x[:, -1], signal, train.w)[1]
    else:
        z = scale(signal, signal, destination_weights)[0]
    estimates = {
        "capacity": capacity(x[:, 2], z, plain),
        "reserve": capacity(x[:, 2], z, linked),
    }
    if curves_only:
        return estimates, linked

    def slope(index):
        col = train.x[:, index]
        return float(train.w @ (col * train.y) / (train.w @ (col**2)))

    estimates["zero"] = x[:, 2] * 0
    estimates["continue"] = x[:, 2]
    estimates["days"] = slope(0) * x[:, 0]
    estimates["rescaled"] = slope(2) * x[:, 2]
    for model in ("linear", "quadratic"):
        for signal in (False, True):
            estimates[model + ("_tl" if signal else "")] = tuned(
                train, x, signal, model == "quadratic", destination_weights
            )
    return estimates, linked
