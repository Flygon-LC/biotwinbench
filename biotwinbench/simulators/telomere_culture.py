"""Statistical observation model for human cell-line summaries, with nested refits."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

PENALTIES = np.logspace(-3, 2, 6)


def mixture(spectra, counts):
    if (
        counts.ndim != 2
        or spectra.shape != (counts.shape[1], 4)
        or not np.isfinite(counts).all()
        or not np.isfinite(spectra).all()
        or counts.min() < 0
        or counts.sum(1).min() <= 0
        or spectra.min() < 0
        or spectra.sum(0).min() <= 0
    ):
        raise ValueError("Invalid composition")
    mat = spectra / spectra.sum(0)
    fit = np.stack([nnls(mat, row)[0] for row in counts])
    if fit.sum(1).min() <= 0:
        raise ValueError("No support for spectrum")
    return fit / fit.sum(1, keepdims=True)


@dataclass(frozen=True)
class Splits:
    outer: np.ndarray
    inner: np.ndarray

    @classmethod
    def create(cls, n, seed=6101):
        if n < 15:
            raise ValueError("Too few lines")
        rng = np.random.default_rng(seed)
        outer = rng.permutation(n) % 5
        inner = np.full((5, n), -1)
        for j in range(5):
            mask = outer != j
            inner[j, mask] = rng.permutation(int(mask.sum())) % 5
        return cls(outer, inner)


def path(x, y, w, test, quadratic):
    train = w > 0
    w = w / train_weight(w)

    def std(v):
        delta = v - w @ v
        sd = np.sqrt(w @ (delta**2))
        return np.divide(delta, sd, out=np.zeros_like(delta), where=sd > 1e-10)

    z = std(x)
    if quadratic:
        i, j = np.triu_indices(z.shape[1])
        z = std(np.column_stack([z, z[:, i] * z[:, j]]))
    mu = w @ y
    u = z[train]
    gram = u.T @ (w[train, None] * u)
    vals, q = np.linalg.eigh(gram)
    coef = q.T @ (u.T @ (w[train] * (y[train] - mu)))
    allcoef = q @ (coef[:, None] / (np.maximum(vals, 0)[:, None] + PENALTIES))
    # Final slope is the coefficient on the added input in the linear model.
    return np.column_stack([np.full(test.sum(), mu), mu + z[test] @ allcoef]), np.r_[
        0.0, allcoef[-1]
    ]


def train_weight(w):
    if not np.isfinite(w).all() or w.min() < 0 or not w.sum() > 0:
        raise ValueError("Invalid multiplicities")
    return w.sum()


def predict(x, y, splits, quadratic=False, counts=None, shift=None):
    n = len(y)
    w = np.ones(n) if counts is None else np.asarray(counts, float)
    if (
        x.ndim != 2
        or len(x) != n
        or y.shape != (n,)
        or w.shape != (n,)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or splits.outer.shape != (n,)
        or splits.inner.shape != (5, n)
        or set(splits.outer) != set(range(5))
    ):
        raise ValueError("Invalid design")
    train_weight(w)
    offset = np.zeros(n) if shift is None else np.asarray(shift)
    if offset.shape != (n,) or not np.isfinite(offset).all():
        raise ValueError("Invalid offset")
    residual = y - offset
    forecast = np.zeros(n)
    slopes = []
    for j in range(5):
        test = splits.outer == j
        fold = splits.inner[j]
        if np.any(fold[test] != -1) or set(fold[~test]) != set(range(5)):
            raise ValueError("Outer rows in tuning")
        loss = np.zeros(7)
        for k in range(5):
            held = fold == k
            fits, _ = path(x, residual, w * (~test & ~held), held, quadratic)
            loss += w[held] @ ((fits - residual[held, None]) ** 2)
        fits, beta = path(x, residual, w * ~test, test, quadratic)
        best = int(loss.argmin())
        forecast[test] = fits[:, best] + offset[test]
        slopes.append(beta[best])
    return forecast, np.array(slopes)


def gain(y, base, extra, w=None):
    return float(
        100
        * (
            1
            - np.average((extra - y) ** 2, weights=w)
            / np.average((base - y) ** 2, weights=w)
        )
    )


def ranks(z, w):
    """Map every observation to its training-only midrank divided by sample size."""
    # Training-only empirical mid-distribution at each observation.
    out = np.empty_like(z, dtype=float)
    for j, v in enumerate(z.T):
        _, idx = np.unique(v, return_inverse=True)
        hits = np.bincount(idx, weights=w)
        out[:, j] = (np.cumsum(hits) - 0.5 * hits)[idx] / w.sum()
    return out


def background(z, w, rank=False):
    """Return partial correlation, residual scale ratio and residuals for [controls, outcome, score]."""
    train_weight(w)
    if z.ndim != 2 or z.shape[1] < 3 or not np.isfinite(z).all() or len(z) != len(w):
        raise ValueError("Invalid residual model")
    z = ranks(z, w) if rank else z
    x = z[:, :-2]
    y = z[:, -2:]
    wt = w / w.sum()
    a = x - wt @ x
    b = y - wt @ y
    sd = np.sqrt(wt @ (a * a))
    a = np.divide(a, sd, out=np.zeros_like(a), where=sd > 1e-10)
    root = np.sqrt(wt[:, None])
    residual = b - a @ np.linalg.lstsq(a * root, b * root, rcond=None)[0]
    vy, vz = wt @ (residual**2)
    if min(vy, vz) < 1e-14:
        raise ValueError("Insufficient residual dispersion")
    corr = float(wt @ (residual[:, 0] * residual[:, 1]) / np.sqrt(vy * vz))
    return corr, float(np.sqrt(vy / vz)), residual


def visit(z, w, f, coeff, rank=False):
    """Score transferred associations, fitting destination parameters on other folds only."""
    if (
        f.outer.shape != (len(z),)
        or set(f.outer) != set(range(5))
        or not np.isfinite(coeff).all()
        or np.any(np.abs(coeff) > 1 + 1e-10)
    ):
        raise ValueError("Invalid transfer")
    errors = np.zeros((len(z), len(coeff) + 2))
    offsets = np.zeros((len(z), len(coeff) + 1))
    for j in range(5):
        held = f.outer == j
        local, scale, res = background(z, w * ~held, rank)
        offsets[held] = scale * np.r_[local, coeff]
        errors[held, 0] = res[held, 0]
        errors[held, 1:] = res[held, :1] - offsets[held] * res[held, 1:]
    return errors, offsets
