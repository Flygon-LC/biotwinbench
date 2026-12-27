"""Regression and transient glucose response in a mixed-age red cell pool."""

import numpy as np

from .telomere_metabolism import PENALTIES, fit


def exposure(days, uniform=False, lifetime=106.0, tau=30.0):
    """Convolution of a decaying spot excess with retained exposure weights."""
    d = np.asarray(days, float)
    if (
        not np.isfinite([tau, lifetime]).all()
        or lifetime <= 0
        or tau <= 0
        or not np.isfinite(d).all()
        or (d < 0).any()
    ):
        raise ValueError("Invalid horizon or clock")
    h = np.minimum(d, lifetime)
    integral = -tau * np.expm1(-h / tau)
    weight = (
        integral / lifetime
        if uniform
        else 2
        * (
            (1 - h / lifetime) * integral
            + tau * (integral - h * np.exp(-h / tau)) / lifetime
        )
        / lifetime
    )
    return np.exp(-(d - h) / tau) * weight


def design(train, query, cols, mode):
    if mode in ("triangular", "uniform"):
        # Reconstruct usual log spot glucose from HbA1c using training visits only.
        a = np.column_stack((np.ones(len(train)), train[:, 0]))
        b = np.linalg.lstsq(a, train[:, 1], rcond=None)[0]

        def transform(x):
            e = x[:, 1] - b[0] - x[:, 0] * b[1]
            return np.c_[x[:, 0], e * exposure(x[:, 4], uniform=mode == "uniform")]

        return transform(train), transform(query)
    return train[:, cols], query[:, cols]


def forecast(x, y, new, cols, mode="linear"):
    """All settings, including the spot reference, are fitted again inside each fold."""
    if mode not in ("linear", "quadratic", "triangular", "uniform"):
        raise ValueError("Invalid model")

    def path(a, b, c):
        u, v = design(a, c, cols, mode)
        return fit(u, b, tuple(range(u.shape[1])), mode == "quadratic").project(v)

    loss = np.zeros(len(PENALTIES))
    for val in np.array_split(np.random.default_rng(341).permutation(len(x)), 5):
        train = np.ones(len(x), bool)
        train[val] = False
        loss += np.square(path(x[train], y[train], x[val]) - y[val, None]).sum(0)
    return path(x, y, new)[:, loss.argmin()]


def forecasts(x, y, q, j, second=False):
    if j not in (0, 1):
        raise ValueError("Expected HbA1c or glucose")
    core = (j, 5) if second else (j,)
    both = (*core, 1 - j)
    out = {"retain": np.zeros(len(q)), "average": np.full(len(q), np.mean(y))}
    for name, cols in [
        ("own", core),
        ("link", both),
        ("tg", core + (2,)),
        ("ratio", core + (3,)),
        ("all", both + (2, 3)),
    ]:
        out[name] = forecast(x, y, q, cols)
    out["own2"] = forecast(x, y, q, core, "quadratic")
    out["link2"] = forecast(x, y, q, both, "quadratic")
    out["duration"] = forecast(x, y, q, both + (4,), "quadratic")
    if j == 0:
        for k in ("triangular", "uniform"):
            out[k] = forecast(x, y, q, both, k)
    dist = np.abs(q[:, j, None] - q[:, j])
    np.fill_diagonal(dist, np.inf)
    ix = np.argsort(dist, kind="stable")[:, :5]
    wrong = np.repeat(q, 5, axis=0)
    wrong[:, 1 - j] = q[ix.flatten(), 1 - j]
    out["wrong"] = forecast(x, y, wrong, both).reshape(-1, 5)
    return out


def turnover(days, recovery, lifetime=106.0, removed=0.1):
    """Log changes in mass and signal under a transient inflow of young cells."""
    t = np.asarray(days, dtype=float)
    r = np.asarray(recovery, dtype=float)
    if (
        not 0 <= removed < 1
        or not np.isfinite(lifetime)
        or lifetime <= 0
        or (t < 0).any()
        or (t >= lifetime).any()
        or (r <= 0).any()
        or not np.isfinite(t).all()
        or not np.isfinite(r).all()
    ):
        raise ValueError("Invalid recovery model domain")
    k = np.log(5) / r
    new = -removed * np.expm1(-k * t)
    young_age = removed * t - new / k
    mass = 1 - removed + new
    return np.log(mass), np.log((1 - removed + 2 * young_age / lifetime) / mass)
