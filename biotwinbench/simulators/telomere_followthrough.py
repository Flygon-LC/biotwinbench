"""Dimensionless blood-marker model and train-only outcome refits for TeloBench."""

import numpy as np
from scipy.special import expit, ndtri


def normal(x, train):
    """Midranks against training people, clipped beyond training extremes."""
    values = np.sort(x[train])
    ranks = (values.searchsorted(x, "left") + values.searchsorted(x, "right")) / 2
    return ndtri(np.clip(ranks, 0.5, len(train) - 0.5) / len(train))


def residuals(age, t, m, train, controls=None):
    """Return adjusted marker positions in the batch. Both marginal distributions are known."""
    all_rows = np.arange(len(age))
    z = np.c_[normal(t, all_rows), normal(m, all_rows)]
    a = (age - age[train].mean()) / 10
    x = np.c_[np.ones(len(age)), a, a * a]
    if controls is not None:
        x = np.column_stack([x, controls])
    return z - x @ np.linalg.lstsq(x[train], z[train], rcond=None)[0]


def slope(e):
    t, m = e.T
    return float(m @ t / (m @ m)) if m @ m > 1e-12 else 0.0


def features(d, train, link, clock=False):
    """Use only covariates and only training distributions for outcome prediction."""
    x = d["base"]
    if clock:
        x = np.c_[x, d["clock"]]
    x = np.where(np.isnan(x), np.nanmedian(x[train], 0), x)
    t, m = (normal(d[k], train) for k in ("t", "m"))
    common = (t + np.sign(link) * m) / np.sqrt(2)
    return {
        "baseline": x,
        "telomere": np.c_[x, t],
        "mitochondrial": np.c_[x, m],
        "shared": np.c_[x, common],
        "both": np.c_[x, t, m],
        "linked": np.c_[x, t, m, t * m, abs(t - link * m)],
        "quadratic": np.c_[x, t, m, t * m, t * t, m * m],
    }


GRID = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])


def predict(x, y, train, test, binary):
    """A family of mean-loss ridge fits. Use an unpenalized intercept."""
    a = x[train]
    sd = a.std(0)
    v = (x - a.mean(0)) / np.where(sd > 1e-9, sd, 1.0)
    v = np.column_stack([np.ones(len(x)), v])
    z = v[train]
    b = y[train]
    reg = GRID[:, None, None] * np.diag([0.0] + [1.0] * (z.shape[1] - 1))
    if not binary:
        coef = np.linalg.solve(
            z.T @ z / len(z) + reg, (z.T @ b / len(z))[None, :, None]
        )
        return v[test] @ coef[:, :, 0].T
    if b.min() == b.max():
        return np.full((len(test), len(GRID)), b[0])
    w = np.zeros((len(GRID), v.shape[1]))
    for _ in range(40):
        p = expit(w @ z.T)
        grad = (p - b) @ z / len(z) + w * np.diagonal(reg, axis1=1, axis2=2)
        hessian = (z.T[None, :, :] * (p * (1 - p))[:, None, :]) @ z / len(z) + reg
        step = np.linalg.solve(hessian, grad[:, :, None])[:, :, 0]
        w -= step
        if abs(step).max() < 1e-9:
            return expit(v[test] @ w.T)
    raise ArithmeticError("Logistic regression did not converge")


def family_state(ages, measurements, train, raw=False):
    """Separate the age component from a maternal signal using training families."""
    if raw:
        scale = measurements[train].std(0)
        z = (measurements - measurements[train].mean(0)) / scale
    else:
        z = np.column_stack([normal(x, train) for x in measurements.T])
        scale = np.ones(z.shape[1])
    x = np.c_[np.ones(len(ages)), ages]
    return z - x @ np.linalg.lstsq(x[train], z[train], rcond=None)[0], scale[0]


def family_predictions(e, train, beta):
    """Predicted residuals. Reference columns are maternal and comparison readings."""
    t, m, o = e.T
    h = np.c_[m, o]
    design = np.c_[m, m * m - m[train].dot(m[train]) / len(train)]
    penalty = 0.1 * len(train) * np.eye(2)
    return np.c_[
        np.zeros(len(t)),
        m * beta,
        m * slope(e[train, :2]),
        design
        @ np.linalg.solve(
            design[train].T @ design[train] + penalty, design[train].T @ t[train]
        ),
        o * slope(e[train][:, [0, 2]]),
        h @ np.linalg.lstsq(h[train], t[train], rcond=None)[0],
    ]


def native_predictions(ages, measurements, train, beta):
    """Robust location-scale readout of a rank forecast, calibrated within a study."""
    e, _ = family_state(ages, measurements, train)
    x = np.c_[np.ones(len(ages)), ages]
    height = (
        x
        @ np.linalg.lstsq(
            x[train], normal(measurements[:, 0], train)[train], rcond=None
        )[0]
    )
    rank = np.c_[family_predictions(e, train, beta), 0.42 * e[:, 1]] + height[:, None]
    y = measurements[train, 0]
    lo, q1, median, q3, hi = np.quantile(y, [0, 0.25, 0.5, 0.75, 1])
    approx = np.clip(median + rank * (q3 - q1) / 1.349, lo, hi)
    direct = np.c_[x, measurements[:, 1]]
    orig = direct @ np.linalg.lstsq(direct[train], y, rcond=None)[0]
    return np.c_[approx, np.full(len(rank), median), orig]
