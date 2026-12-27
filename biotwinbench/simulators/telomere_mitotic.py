"""Fit conditional forecasts of population growth and a linked assay from short histories."""

from dataclasses import dataclass

import numpy as np

PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
COMPARATORS = ("zero", "days", "linear", "proportional", "ridge", "quadratic")


def project(first, second, dates, ceiling=60.0):
    t1, d1 = first[:2]
    t2, d2 = second[:2]
    h = np.asarray(dates, float) - t2
    if (
        not np.isfinite([t1, d1, t2, d2, ceiling]).all()
        or t2 <= t1
        or not np.isfinite(h).all()
        or np.any(h <= 0)
        or ceiling <= 0
    ):
        raise ValueError("Invalid times or division history")
    v = np.clip((d2 - d1) / (t2 - t1), 0.0, 2.0)
    x = v * h
    remaining = max(5.0, ceiling - d2)
    return h, v, x, -remaining * np.expm1(-x / remaining)


@dataclass(frozen=True)
class History:
    groups: np.ndarray
    weights: np.ndarray
    design: np.ndarray
    actual: np.ndarray
    saturation: np.ndarray
    first: np.ndarray
    nseries: int

    @classmethod
    def make(cls, traces, channel=2):
        items = []
        for group, path in traces:
            a = np.asarray(path, float)
            if (
                a.ndim != 2
                or a.shape[1] < 2
                or len(a) < 3
                or not np.isfinite(a).all()
                or np.any(np.diff(a[:, 0]) <= 0)
            ):
                raise ValueError("Need three or more ordered readings")
            h, v, x, cap = project(a[0], a[1], a[2:, 0])
            n = len(h)
            z = np.column_stack(
                [
                    h,
                    np.full(n, v),
                    np.full(n, a[1, 1]),
                    x,
                    np.full(n, a[1, 0] - a[0, 0]),
                ]
            )
            y = (a[2:, 1] - a[1, 1])[:, None]
            if channel is not None:
                if not 2 <= channel < a.shape[1]:
                    raise ValueError("Invalid assay")
                z = np.column_stack(
                    [
                        z,
                        np.full(n, a[1, channel]),
                        np.full(n, a[1, channel] - a[0, channel]),
                    ]
                )
                y = np.column_stack([y, a[2:, channel] - a[1, channel]])
            items.append((group, z, y, cap))
        if not items:
            raise ValueError("No trajectories")
        _, idx, count = np.unique(
            [v[0] for v in items], return_inverse=True, return_counts=True
        )
        lengths = [len(t[1]) for t in items]
        nlines = len(count)
        return cls(
            np.repeat(idx, lengths),
            np.repeat(1 / (nlines * count[idx] * lengths), lengths),
            *(np.concatenate(col) for col in list(zip(*items, strict=True))[1:]),
            np.concatenate([np.arange(n) == 0 for n in lengths]),
            len(items),
        )

    @property
    def n(self):
        return len(np.unique(self.groups))

    def subset(self, mask):
        groups = self.groups[mask]
        w = self.weights[mask]
        if not len(w):
            raise ValueError("Empty fold")
        # Select whole lines. The original weights already balance subcultures within lines.
        return History(
            groups,
            w / w.sum(),
            self.design[mask],
            self.actual[mask],
            self.saturation[mask],
            self.first[mask],
            int(self.first[mask].sum()),
        )

    def split(self):
        for k in np.unique(self.groups):
            yield self.subset(self.groups != k), self.subset(self.groups == k)

    def losses(self, err, first_only=False):
        # Equal weight per donor, subculture and retained visit, in that order.
        w = self.weights.copy()
        if first_only:
            starts = np.flatnonzero(self.first)
            w[starts] *= np.diff(np.r_[starts, len(w)])
            w[~self.first] = 0.0
        g = np.unique(self.groups, return_inverse=True)[1]
        return np.bincount(g, w * err) / np.bincount(g, w)


def slope(x, y, w):
    den = w @ (x * x)
    if den <= 1e-14:
        raise ValueError("No variation for slope")
    return float(w @ (x * y) / den)


def ridge_grid(train, test, j, quad):
    """Use only training transforms, including for the second-order terms."""
    w = train.weights
    y = train.actual[:, j]
    a = train.design[:, : 5 + 2 * j]
    b = test.design[:, : 5 + 2 * j]

    def scale(a, b):
        c = w @ a
        sd = np.sqrt(w @ ((a - c) ** 2))
        inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-10)
        return (a - c) * inv, (b - c) * inv

    a, b = scale(a, b)
    if quad:
        i, k = np.triu_indices(a.shape[1])
        a, b = scale(np.c_[a, a[:, i] * a[:, k]], np.c_[b, b[:, i] * b[:, k]])
    gram = (a.T * w) @ a
    rhs = a.T @ (w * (y - w @ y))
    return np.column_stack(
        [
            w @ y + b @ np.linalg.solve(gram + p * np.eye(len(rhs)), rhs)
            for p in PENALTIES
        ]
    )


def tuned(train, test, j, quad=False):
    if train.n < 3:
        raise ValueError("At least three source lines required")
    err = []
    for tr, va in train.split():
        delta = ridge_grid(tr, va, j, quad) - va.actual[:, j, None]
        err.append(va.weights @ (delta**2))
    k = int(np.argmin(np.mean(err, axis=0)))
    return ridge_grid(train, test, j, quad)[:, k], PENALTIES[k]


def forecast(train, test, j):
    w = train.weights
    x = train.design[:, 3]
    actual = train.actual[:, 0]
    a = slope(x, actual, w)
    rate = min(0.0, slope(actual, train.actual[:, j], w)) if j else 1.0
    day = slope(train.design[:, 0], train.actual[:, j], w)
    h = test.design[:, 0]
    full = test.design[:, 3]
    predictions = {
        "zero": np.zeros_like(h),
        "days": day * h,
        "linear": rate * full,
        "proportional": rate * a * full,
        "saturating": rate * test.saturation,
    }
    params = {"scale": a, "molecular_rate": rate, "daily_rate": day}
    for name in ("ridge", "quadratic"):
        predictions[name], params[name] = tuned(train, test, j, name == "quadratic")
    return predictions, params


def local(data, j):
    out = np.zeros(len(data.weights))
    for tr, va in data.split():
        out[data.groups == va.groups[0]] = tuned(tr, va, j)[0]
    return out


def adjusted(test, j, rate):
    """Learn a correction to the transferred curve without using a held-out line's future."""
    from dataclasses import replace

    base = test.saturation * (rate if j else 1.0)
    residual = test.actual.copy()
    residual[:, j] -= base
    return base + local(replace(test, actual=residual), j)


def refit_growth(test):
    """Nested by donor. Only the training donors determine the two growth parameters."""
    reserve = np.maximum(5, np.arange(5.0, 200.5, 0.5)[:, None] - test.design[:, 2])
    x = test.design[:, 3]
    grid = -reserve * np.expm1(-x / reserve)
    estimates = np.zeros_like(x)
    ref = np.zeros_like(x)
    for tr, va in test.split():
        mask = test.groups == va.groups[0]
        i = np.argmin((grid[:, ~mask] - tr.actual[:, 0]) ** 2 @ tr.weights)
        estimates[mask] = grid[i, mask]
        ref[mask] = x[mask] * slope(tr.design[:, 3], tr.actual[:, 0], tr.weights)
    return estimates, ref


def passage_prediction(train, test, features):
    """A refittable passage model for log change with optional estimated or supplied growth."""
    if tuple(features) not in ((0,), (1,), (0, 1)):
        raise ValueError("Choose passage and/or growth")
    w = np.sqrt(train.weights)
    a = train.design[:, features] * w[:, None]
    y = train.actual[:, 1] * w
    coefficient = np.linalg.lstsq(a, y, rcond=None)[0]
    return test.design[:, features] @ coefficient
