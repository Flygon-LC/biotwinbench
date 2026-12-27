"""Relative ordering from a biopsy. Population research comparisons only."""

import numpy as np


class NoComparisons(ValueError):
    """A resample has no events or has no trainable comparisons."""


def burden(measurement, counts):
    """Shorter readings have larger percentiles. Ties share a weighted midrank."""
    x = np.asarray(measurement, float)
    w = np.asarray(counts, float)
    if (
        x.ndim != 1
        or x.shape != w.shape
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError("Invalid rank inputs")
    diff = x[:, None] - x
    return ((diff < 0) @ w + 0.5 * ((diff == 0) @ w)) / w.sum()


def relative(q, first, second, hazard=1.55):
    if not np.isfinite(hazard) or hazard <= 0:
        raise ValueError("Positive hazard ratio required")
    v = (q[first] - q[second]) * np.log(hazard)
    return np.exp(-np.logaddexp(0, -v))


class Pairs:
    def __init__(self, time, status, counts, end=60):
        t, y, w = [np.asarray(a, float) for a in (time, status, counts)]
        if (
            t.ndim != 1
            or t.shape != w.shape
            or y.shape != t.shape
            or not np.isfinite([t, y, w]).all()
            or not np.isin(y, [0, 1]).all()
            or min(t) <= 0
            or min(w) <= 0
            or not end > 0
        ):
            raise ValueError("Invalid follow-up")
        i, j = np.where((y[:, None] == 1) & (t[:, None] <= end) & (t[:, None] < t))
        if not len(i):
            raise NoComparisons("No ordered event")
        self.n = len(t)
        self.i, self.j = i, j
        self.weights = w[i] * w[j]
        self.mass = self.weights / self.weights.sum()

    def predict(self, q, hazard=1.55):
        return relative(q, self.i, self.j, hazard)

    def score(self, p):
        if (
            p.shape != self.mass.shape
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise ValueError("Invalid forecast")
        return {
            "error": self.mass @ ((1 - p) ** 2),
            "concordance": self.mass
            @ ((p > 0.5 + 1e-10) + 0.5 * (abs(p - 0.5) <= 1e-10)),
        }

    def remaining(self, terms):
        """Aggregate sufficient statistics after removing both ends of each pair."""
        a = terms * self.weights[:, None]
        by = np.zeros((self.n, a.shape[1]))
        np.add.at(by, self.i, a)
        np.add.at(by, self.j, a)
        # The comparison between the two people was subtracted twice.
        return a.sum(0) - by[self.i] - by[self.j] + a

    def fit(self, values, penalty=0.1, base=0.5):
        """Linear pair differences, centered on a constant or antisymmetric prior."""
        if (
            not np.isfinite(penalty)
            or penalty <= 0
            or values.ndim != 2
            or len(values) != self.n
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid design")
        d = values[self.i] - values[self.j]
        return self.fit_differences(d, penalty, base)

    def fit_differences(self, d, penalty=0.1, base=0.5):
        """The caller supplies antisymmetric features, including the sign-only rule."""
        if (
            d.ndim != 2
            or len(d) != len(self.i)
            or not np.isfinite(d).all()
            or not np.isfinite(penalty)
            or penalty <= 0
        ):
            raise ValueError("Invalid comparison features")
        k = d.shape[1]
        gram = (d[:, :, None] * d[:, None, :]).reshape(len(d), k * k)
        stats = self.remaining(
            np.c_[
                np.ones(len(d)), d * np.broadcast_to(1 - base, (len(d),))[:, None], gram
            ]
        )
        if min(stats[:, 0]) < 0.5:
            raise NoComparisons("Cannot train after exclusion")
        lhs = stats[:, k + 1 :].reshape(-1, k, k) + penalty * stats[
            :, 0, None, None
        ] * np.eye(k)
        # Use an explicit last axis under NumPy 2.
        b = np.linalg.solve(lhs, stats[:, 1 : k + 1, None])[:, :, 0]
        return np.clip(base + (d * b).sum(1), 0, 1)


def forecasts(a, counts, kind, end=60, penalty=0.1):
    """Columns are time, status, and one or more baseline readouts."""
    p = Pairs(a[:, 0], a[:, 1], counts, end)
    z = [4 * burden(x, counts) for x in a[:, 2:].T]
    if kind == "cells":
        if len(z) != 4:
            raise ValueError("Four cell readings required")
        return p, {
            k: p.predict(np.floor(r))
            for k, r in zip(
                ("at2", "neighbor", "scar_at2", "scar_neighbor"), z, strict=True
            )
        }
    x = z[0]
    q = np.floor(x)
    prior = p.predict(q)
    if kind == "paired":
        u = z[1]
        both = np.c_[u, x]
        return p, {
            "lung": prior,
            "blood": p.predict(np.floor(u)),
            "fit_blood": p.fit(u[:, None], penalty),
            "joint": p.fit(both, penalty),
            "anchored": p.fit(u[:, None], penalty, prior),
            "product": p.fit(np.c_[both, (x - 2) * (u - 2)], penalty),
        }
    if kind != "lung":
        raise ValueError("Unknown study")
    flex = np.c_[x, (x - 2) ** 2, (x - 2) ** 3]
    return p, {
        "flat": np.full(len(prior), 0.5),
        "lung": prior,
        "low": p.predict(q, 1.33),
        "high": p.predict(q, 1.80),
        "reverse": p.predict(q, 1 / 1.55),
        "median": p.predict((x >= 2).astype(float), 2.24),
        "smooth": p.predict(x),
        "local_q": p.fit(q[:, None], penalty),
        "local": p.fit(x[:, None], penalty),
        "flex": p.fit(flex, penalty),
        "residual": p.fit(flex, penalty, prior),
    }


def power_link(measurement, hazard=0.35, base=np.e):
    """Relative log hazards. A common assay multiplier contributes only a constant."""
    x = np.asarray(measurement, float)
    if (
        x.ndim != 1
        or not np.isfinite(x).all()
        or min(x) <= 0
        or not (np.isfinite([hazard, base]).all() and hazard > 0 and base > 1)
    ):
        raise ValueError("Invalid power model")
    return np.log(x) * (np.log(hazard) / np.log(base))


def risk_gain(time, status, w, log_hazard, end=60):
    """Breslow log score relative to uniform. Risk sets include tied exits."""
    case = np.flatnonzero((status == 1) & (time <= end))
    at = time[None, :] >= time[case, None]
    keep = at.sum(1) > 1
    case, at = case[keep], at[keep]
    if not len(case):
        raise NoComparisons("No usable risk sets")
    rates = np.exp(log_hazard - np.max(log_hazard))
    return np.average(
        np.log(rates[case]) - np.log((at @ (w * rates)) / (at @ w)), weights=w[case]
    )
