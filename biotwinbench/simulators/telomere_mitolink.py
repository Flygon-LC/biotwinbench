"""Short-history transitions for two noisy assays and a growth measurement."""

from dataclasses import dataclass, replace

import numpy as np

GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
SELECT = {
    "history": list(range(9)),
    "growth": list(range(13)),
    "assay": list(range(9)) + [13, 14, 15],
    "linked": list(range(16)),
}


@dataclass(frozen=True)
class Windows:
    donor: np.ndarray
    series: np.ndarray
    x: np.ndarray
    y: np.ndarray
    extra: np.ndarray
    first: np.ndarray
    w: np.ndarray

    @classmethod
    def make(cls, rows, reverse=False):
        panel = []
        others = {}
        for i, (k, v) in enumerate(rows):
            if (
                v.ndim != 2
                or v.shape[1] != 4
                or not np.isfinite(v).all()
                or np.any(np.diff(v[:, 0]) <= 0)
            ):
                raise ValueError("Need ordered complete measurements")
            a = v[:, [0, 1, 3, 2]] if reverse else v
            for j in range(1, len(a)):
                t, _, y, _ = a[j]
                dt, dg, dy, dz = a[j] - a[j - 1]
                age, total, net, aux = a[j] - a[0]
                others.setdefault(k, []).append((i, t, dz, aux, dt))
                if j == len(a) - 1:
                    continue
                h = a[j + 1, 0] - t
                r = min(3.0, h / dt)
                x = [
                    h,
                    dt,
                    np.log(h),
                    np.log(dt),
                    age,
                    np.log1p(age),
                    dy,
                    net,
                    dy * r,
                    dg,
                    dg / dt,
                    h * dg / dt,
                    total,
                    dz,
                    aux,
                    dz * r,
                ]
                panel.append((k, i, x, a[j + 1, 2] - y, t, j == 1))
        alternate = []
        for k, i, x, _, t, _ in panel:
            prior = [s for s in others[k] if s[0] != i and s[1] <= t]
            if not prior:
                alternate.append([np.nan] * 3)
                continue
            last = max(a[1] for a in prior)
            alternate.append(
                np.mean(
                    [
                        [d, n, d * min(3.0, x[0] / dt)]
                        for _, b, d, n, dt in prior
                        if b == last
                    ],
                    axis=0,
                )
            )
        if not panel:
            raise ValueError("No complete forecast")
        keys, series, x, y, _, first = map(np.asarray, zip(*panel, strict=True))
        ids = np.unique(keys, return_inverse=True)[1]
        return cls(ids, series, x, y, np.array(alternate), first, weights(ids, series))

    @property
    def n(self):
        return len(np.unique(self.donor))

    def subset(self, mask):
        d, s = self.donor[mask], self.series[mask]
        if not len(d):
            raise ValueError("Empty subset")
        return Windows(
            d,
            s,
            self.x[mask],
            self.y[mask],
            self.extra[mask],
            self.first[mask],
            weights(d, s),
        )

    def split(self):
        for i in np.unique(self.donor):
            keep = self.donor != i
            yield self.subset(keep), ~keep

    def losses(self, err):
        g = np.unique(self.donor, return_inverse=True)[1]
        return np.bincount(g, self.w * err) / np.bincount(g, self.w)

    def substitute(self):
        if not np.isfinite(self.extra).all():
            raise ValueError("Series with no eligible substitute")
        return replace(self, x=np.c_[self.x[:, :13], self.extra])


def weights(groups, series):
    _, ix, n = np.unique(series, return_inverse=True, return_counts=True)
    _, k, m = np.unique(groups, return_inverse=True, return_counts=True)
    per_group = np.bincount(k, 1 / n[ix])
    return 1 / (len(m) * per_group[k] * n[ix])


def features(d, cols, quadratic):
    a = d.x[:, cols]
    if quadratic:
        i, j = np.triu_indices(len(cols))
        a = np.c_[a, a[:, i] * a[:, j]]
    return a


def grid(train, test, model, quadratic):
    cols = SELECT[model] if isinstance(model, str) else list(model)
    a = features(train, cols, quadratic)
    b = features(test, cols, quadratic)
    w = train.w
    c = w @ a
    sd = np.sqrt(w @ ((a - c) ** 2))
    inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-10)
    a = (a - c) * inv
    b = (b - c) * inv
    y = w @ train.y
    u, s, v = np.linalg.svd(a * np.sqrt(w[:, None]), full_matrices=False)
    rhs = (u.T @ (np.sqrt(w) * (train.y - y))) * s
    return y + ((b @ v.T) @ (rhs[:, None] / (s[:, None] ** 2 + GRID)))


def tune(train, model, quadratic=False):
    if train.n < 2:
        raise ValueError("Need independent training lines")
    scores = []
    for a, mask in train.split():
        b = train.subset(mask)
        scores.append(b.w @ ((grid(a, b, model, quadratic) - b.y[:, None]) ** 2))
    return int(np.argmin(np.mean(scores, axis=0)))


def local(d, model):
    p = np.zeros(len(d.y))
    for a, mask in d.split():
        p[mask] = grid(a, d.subset(mask), model, False)[:, tune(a, model)]
    return p


def predict(a, b):
    h = a.x[:, 0]
    p = {
        "zero": np.zeros(len(b.y)),
        "average": -0.5 * b.x[:, 6],
        "time": b.x[:, 0] * ((a.w * h) @ a.y) / ((a.w * h) @ h),
    }
    penalties = {}
    for quad in [False, True]:
        for model in SELECT:
            name = model + ("_quadratic" if quad else "")
            j = tune(a, model, quad)
            p[name] = grid(a, b, model, quad)[:, j]
            penalties[name] = GRID[j]
    return p, penalties


@dataclass(frozen=True)
class RateClock:
    """Estimate a single log change rate for the selected time scale."""

    exponent: float
    slope: float

    @staticmethod
    def time(days, speed, exponent):
        if (
            not 0 <= exponent <= 1
            or not np.isfinite(days).all()
            or not np.isfinite(speed).all()
            or np.any(np.asarray(days) < 0)
        ):
            raise ValueError("Check elapsed days, growth rate and exponent")
        return np.asarray(days) * np.maximum(0.0, speed) ** exponent

    @classmethod
    def fit(cls, days, speed, y, w, exponent=0.5):
        h = cls.time(days, speed, exponent)
        denom = (w * h) @ h
        if not denom > 0:
            raise ValueError("Need positive exposure")
        return cls(exponent, float((w * h) @ y / denom))

    def forecast(self, days, speed):
        return self.slope * self.time(days, speed, self.exponent)


@dataclass(frozen=True)
class EarlyTransition:
    """Predict log telomere change from two readings and a target lab's early growth scale."""

    intercept: float
    coefficients: np.ndarray
    penalty: float
    growth: bool

    @classmethod
    def fit(cls, d, growth):
        # The fixed-origin study keeps elapsed days, speed, then observation index.
        cols = (0, 3, 4, 5, 6, 7, 1, 8) if growth else (0, 3, 4, 5, 6, 7)
        penalty = GRID[tune(d, cols)]
        a = d.x[:, cols].copy()
        if growth:
            if np.any(a[:, 6] <= 0):
                raise ValueError("Positive training speeds required")
            a[:, 6:] /= np.exp(d.w @ np.log(a[:, 6]))
        mean = d.w @ a
        sd = np.sqrt(d.w @ (a - mean) ** 2)
        inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-10)
        z = (a - mean) * inv
        coef = inv * np.linalg.solve(
            z.T @ (d.w[:, None] * z) + penalty * np.eye(len(cols)),
            z.T @ (d.w * (d.y - d.w @ d.y)),
        )
        return cls(float(d.w @ d.y - mean @ coef), coef, penalty, growth)

    def forecast(self, days, gap, prior_log_change, speed=None, lab_speed=None):
        t, g, y = np.broadcast_arrays(
            np.asarray(days, float),
            np.asarray(gap, float),
            np.asarray(prior_log_change, float),
        )
        if (
            not all(np.isfinite(a).all() for a in (t, g, y))
            or np.any(t <= 0)
            or np.any(g <= 0)
        ):
            raise ValueError(
                "Positive finite durations and a finite log change required"
            )
        x = [t, np.log(t), g, t + g, y, y * np.minimum(3, t / g)]
        if self.growth:
            v, typical = np.asarray(speed, float), np.asarray(lab_speed, float)
            if (
                not (np.isfinite(v).all() and np.isfinite(typical).all())
                or np.any(v < 0)
                or np.any(typical <= 0)
            ):
                raise ValueError(
                    "Provide a nonnegative speed and positive reference speed"
                )
            x.extend((v / typical, t * v / typical))
        return (
            self.intercept
            + np.stack(np.broadcast_arrays(*x), axis=-1) @ self.coefficients
        )
