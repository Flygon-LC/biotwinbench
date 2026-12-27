"""Refittable observation models for telomere junction measurements. Unranked."""

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def fit(x, y, test, binary=True, weights=None):
    """Training-only imputation and scaling. Return logits or predicted continuous values."""
    x, y, test = (np.asarray(a, float) for a in (x, y, test))
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    if (
        x.ndim != 2
        or test.ndim != 2
        or x.shape[1] != test.shape[1]
        or y.shape != (len(x),)
        or w.shape != y.shape
        or np.any(w <= 0)
        or not np.isfinite(w + y).all()
    ):
        raise ValueError("bad design")
    if binary and set(y) != {0, 1}:
        raise ValueError("both outcomes required")
    if not np.isfinite(x).all() or not np.isfinite(test).all():
        med = np.nanmedian(x, axis=0)
        x, test = [np.where(np.isnan(t), med, t) for t in (x, test)]
    if not np.isfinite(x).all() or not np.isfinite(test).all():
        raise ValueError("missing feature")
    mu = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))

    def design(a):
        return np.column_stack(
            (np.ones(len(a)), (a - mu) / np.where(sd > 1e-10, sd, 1))
        )

    a = design(x)
    p = np.eye(a.shape[1])
    p[0, 0] = 0
    if not binary:
        return design(test) @ np.linalg.solve(a.T @ (w[:, None] * a) + p, a.T @ (w * y))
    b = np.zeros(a.shape[1])

    def loss(b):
        z = a @ b
        return w @ (np.logaddexp(0, z) - y * z) + 0.5 * b[1:] @ b[1:]

    for _ in range(80):
        q = expit(a @ b)
        delta = np.linalg.solve(
            a.T @ ((w * q * (1 - q))[:, None] * a) + p, a.T @ (w * (q - y)) + p @ b
        )
        if np.max(abs(delta)) < 1e-8:
            break
        rate = 1.0
        while rate > 1e-5 and loss(b - rate * delta) > loss(b) + 1e-12:
            rate *= 0.5
        b -= rate * delta
    else:
        raise RuntimeError("failed logistic fit")
    return design(test) @ b


def auc(y, score):
    y = np.asarray(y, bool)
    n = int(y.sum())
    if not 0 < n < len(y):
        raise ValueError("AUC needs two classes")
    return (rankdata(score)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def match(groups, risk):
    """Adjacent pairs within held-out strata. Each odd leftover stays fixed."""
    g = np.asarray(groups)
    if g.shape != risk.shape or not np.isfinite(risk).all():
        raise ValueError("unpaired risks")
    runs = []
    for k in np.unique(g):
        ix = np.flatnonzero(g == k)
        order = ix[np.argsort(risk[ix], kind="stable")]
        runs.append(order[: len(ix) // 2 * 2].reshape(-1, 2))
    return np.vstack(runs)


def exchange(y, pred, swapped, pairs, rng):
    """Monte Carlo tail, lower squared error favored. Keep original ties."""
    if not pairs.size:
        return 1.0
    d = (((swapped - y) ** 2 - (pred - y) ** 2)[pairs]).sum(axis=1)
    return (
        1 + np.count_nonzero(rng.integers(2, size=(4999, len(d))) @ d <= 1e-12)
    ) / 5000


def folds(groups, rng):
    labels = np.asarray(groups)
    out = np.empty(len(labels), int)
    for g in np.unique(labels):
        ix = rng.permutation(np.flatnonzero(labels == g))
        out[ix] = (np.arange(len(ix)) + rng.integers(5)) % 5
    return out


def source_rank(project, group):
    """Rank check for an aliased case comparison."""
    design = (np.asarray(project)[:, None] == np.unique(project)).astype(float)
    return [
        int(np.linalg.matrix_rank(a))
        for a in (design, np.column_stack((design, group)))
    ]


def peers(values, group, minimum=10):
    """Use only eligible peers. Each row excludes its own value."""
    v = np.asarray(values, float)
    g = np.asarray(group)
    if minimum < 2 or g.shape != (len(v),) or not np.isfinite(v).all():
        raise ValueError("invalid peer set")
    out = np.full_like(v, np.nan)
    for label in np.unique(g):
        m = g == label
        if m.sum() >= minimum:
            out[m] = (v[m].sum(axis=0) - v[m]) / (m.sum() - 1)
    return out
