"""Cross-study probability checks for laboratory and follow-up outcomes.

Research summaries only. The two-stage observation model keeps the simultaneous
marker distinct from later events. No patient-level output is published.
"""

from dataclasses import dataclass

import numpy as np


def percentiles(values):
    values = np.asarray(values, float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid assay batch")
    a = np.sort(values)
    return (a.searchsorted(values, "left") + a.searchsorted(values, "right")) / (
        2 * len(a)
    )


def horizon(times, status, years, weighted=False):
    """Known outcomes and optional Kaplan-Meier censor weights at a fixed date."""
    time = np.asarray(times, float)
    status = np.asarray(status, float)
    if (
        time.ndim != 1
        or status.shape != time.shape
        or not np.isfinite(time).all()
        or np.any(time < 0)
        or not np.isin(status, [0, 1]).all()
        or not 0 < years < 100
    ):
        raise ValueError("Invalid follow-up")
    h = 365.25 * years
    positive = (time <= h) & (status == 1)
    w = (positive | (time >= h)).astype(float)
    if weighted:
        for t in np.unique(time[(status == 0) & (time < h)]):
            at_risk = (time >= t).sum()
            lost = ((time == t) & (status == 0)).sum()
            if at_risk > lost:
                w[time > t] /= 1 - lost / at_risk
    return positive.astype(float), w


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -z))


@dataclass
class Logistic:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def probability(self, x):
        return sigmoid(self.coef[0] + ((x - self.center) / self.scale) @ self.coef[1:])


def fit(x, y, w, penalty=0.05):
    if (
        x.ndim != 2
        or len(x) != len(y)
        or y.shape != w.shape
        or y.ndim != 1
        or np.any(w <= 0)
        or not np.isfinite(w).all()
        or not np.isfinite(x).all()
        or not np.isfinite(penalty)
        or penalty <= 0
        or not np.isin(y, [0.0, 1.0]).all()
        or np.unique(y).size < 2
    ):
        raise ValueError("Invalid data or penalty")
    w = w / w.sum()
    center = w @ x
    sd = np.sqrt(w @ ((x - center) ** 2))
    scale = np.where(sd < 1e-10, 1.0, sd)
    design = np.column_stack((np.ones(len(y)), (x - center) / scale))
    reg = np.diag(np.r_[0.0, np.full(x.shape[1], penalty)])
    b = np.zeros(design.shape[1])

    def cost(t):
        z = design @ t
        return w @ (np.logaddexp(0, z) - y * z) + 0.5 * t @ reg @ t

    for _ in range(100):
        p = sigmoid(design @ b)
        grad = design.T @ (w * (p - y)) + reg @ b
        if np.max(abs(grad)) < 1e-10:
            break
        h = (design.T * (w * p * (1 - p))) @ design + reg
        step = np.linalg.solve(h, grad)
        alpha = 1.0
        while cost(b - alpha * step) > cost(b) + 1e-14:
            alpha *= 0.5
            if alpha < 1.0e-9:
                raise ValueError("Damping failed")
        b -= alpha * step
    else:
        raise ValueError("Ridge failed to converge")
    return Logistic(center, scale, b)


def tune(x, y, w):
    rng = np.random.default_rng(9087)
    fold = np.empty(len(y), int)
    for label in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == label))
        fold[idx] = np.arange(len(idx)) % 5

    def loss(lam):
        p = np.empty_like(y, float)
        for k in range(5):
            use = fold != k
            p[~use] = fit(x[use], y[use], w[use], lam).probability(x[~use])
        return w @ ((p - y) ** 2)

    return min((0.0005, 0.005, 0.05, 0.5), key=loss)


def measure(y, w, p):
    if (
        not np.isin(y, [0, 1]).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Probabilities")
    pos = y == 1
    if pos.all() or not pos.any():
        raise ValueError("Need both classes")
    delta = p[pos, None] - p[~pos]
    # Vectorized products can split identical clinical profiles by a few ulps.
    delta[np.abs(delta) <= 1e-12] = 0.0
    auc = (
        w[pos]
        @ ((delta > 0) + 0.5 * (delta == 0))
        @ w[~pos]
        / (w[pos].sum() * w[~pos].sum())
    )
    return {
        "brier": np.average((p - y) ** 2, weights=w),
        "auc": auc,
        "gap": np.average(y - p, weights=w),
    }


def paired(y, w, baseline, p):
    a = (baseline - y) ** 2 * w
    b = (p - y) ** 2 * w
    draws = np.random.default_rng(9087).multinomial(
        len(y), np.full(len(y), 1 / len(y)), 10000
    )
    denominator = draws @ a
    valid = denominator > 0
    if not valid.any():
        raise ValueError("Undefined relative gain for perfect comparator")
    return {
        "gain": 100 * (1 - b.sum() / a.sum()),
        "range": np.quantile(
            100 * (1 - (draws @ b)[valid] / denominator[valid]), [0.025, 0.975]
        ).tolist(),
    }


def reassign(model, x, nbase, strata, y, w):
    """Break the match within clinical strata, preserving linked readings together."""
    rng = np.random.default_rng(9087)
    idx = np.tile(np.arange(len(y)), (9999, 1))
    for group in np.unique(strata):
        keep = strata == group
        idx[:, keep] = rng.permuted(idx[:, keep], axis=1)
    v = ((x - model.center) / model.scale) * model.coef[1:]
    fixed = model.coef[0] + v[:, :nbase].sum(1)
    simulated = sigmoid(fixed + v[:, nbase:].sum(1)[idx])
    null = (simulated - y) ** 2 @ w
    true = (model.probability(x) - y) ** 2 @ w
    return {
        "tail": (1 + int(np.sum(null <= true + 1e-12))) / 10000,
        "gain_vs_median": 100 * (1 - true / np.median(null)),
        "movable": int((idx != np.arange(len(y))).any(0).sum()),
    }


def anchor_features(clinical, log_reading, method, rng=None):
    """Batch-specific measurement reference. All inputs must precede assay scoring."""
    x = np.asarray(clinical, float)
    a = np.asarray(log_reading, float)
    if (
        x.ndim != 2
        or x.shape[1] != 7
        or a.shape != (len(x),)
        or not np.isfinite(a).all()
        or not np.isin(x[:, 4], [0, 1]).all()
    ):
        raise ValueError("Invalid reference batch")
    if method == "clinical":
        return x
    if method == "rank":
        z = percentiles(a)
    elif method == "raw":
        z = a
    else:
        use = x[:, 4] == 1
        if method == "other":
            use = ~use
        elif method == "batch":
            use = np.ones(len(x), bool)
        elif method == "random" and rng is not None:
            use = rng.permutation(use)
        elif method != "mycn":
            raise ValueError("Unknown reference")
        if not use.any():
            raise ValueError("Empty reference subset")
        z = a - np.median(a[use])
    return np.column_stack((x, z, z * z))


def landmark(follow_up, years):
    """Return survivors observed at the landmark and their state from the past only.

    Columns are overall follow-up days, death flag, first-event follow-up days,
    and first-event flag. A first event could itself be death.
    """
    data = np.asarray(follow_up, float)
    if (
        not 0 < years < 5
        or data.ndim != 2
        or data.shape[1] != 4
        or not np.isfinite(data).all()
        or not np.isin(data[:, [1, 3]], [0, 1]).all()
        or (data[:, [0, 2]] < 0).any()
    ):
        raise ValueError("Invalid dated history")
    t = 365.25 * years
    current = (data[:, 2] <= t) & (data[:, 3] == 1)
    observed = (data[:, 0] > t) & ((data[:, 2] >= t) | current)
    state = np.column_stack((current, np.where(current, 1 - data[:, 2] / t, 0.0)))
    return observed, state[observed]


def route_features(clinical, content, expression):
    """Compare a saturating two-marker index with single and joint controls."""
    x = np.asarray(clinical, dtype=float)
    c, t = percentiles(content), percentiles(expression)
    if x.ndim != 2 or not len(c) == len(t) == len(x) or not np.isfinite(x).all():
        raise ValueError("Inconsistent inputs")
    return {
        "clinical": x,
        "content": np.c_[x, c],
        "rna": np.c_[x, t],
        "linear": np.c_[x, c, t],
        "interaction": np.c_[x, c, t, c * t],
        "flexible": np.c_[x, c, t, c**2, t**2, c * t],
        "max": np.c_[x, np.maximum(c, t)],
        "min": np.c_[x, np.minimum(c, t)],
        "routes": np.c_[x, c + t - c * t],
    }
