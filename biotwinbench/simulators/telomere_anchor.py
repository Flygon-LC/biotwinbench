"""Infer missing telomere differences with shared or private cell fluctuations."""

from functools import lru_cache
from itertools import combinations

import numpy as np

from .telomere_profiles import nested

CELLS = "NMBKG"
NETWORK = ("NK", "BG")


def scatter(*sheets, adjust=True):
    """Cell readings followed by age and sex, possibly in bootstrap batches."""
    pooled = 0
    total = 0
    for s in sheets:
        if s.shape[-1] != 7 or s.shape[-2] < 4 or not np.isfinite(s).all():
            raise ValueError("expected complete five-cell profiles with age and sex")
        z = s - s.mean(-2, keepdims=True)
        y = z[..., :5]
        if adjust:
            x = z[..., 5:]
            y = y - x @ (np.linalg.pinv(x) @ y)
        pooled = pooled + y.swapaxes(-1, -2) @ y
        total += s.shape[-2]
    return pooled / total


@lru_cache(None)
def system(n, edges):
    if n not in (4, 5) or len(edges) > 2:
        raise ValueError("expected four or five cell groups")
    loading = np.eye(n).tolist()
    for e in edges:
        if len(e) != 2 or len(set(e)) != 2 or not set(e) <= set(CELLS[:n]):
            raise ValueError("unknown or duplicate cell")
        loading.append([int(k in e) for k in CELLS[:n]])
    loading = np.asarray(loading).T
    i, j = np.triu_indices(n, 1)
    a = (loading[i] - loading[j]) ** 2
    if np.linalg.matrix_rank(a) < a.shape[1]:
        raise ValueError("indistinguishable components")
    return loading, i, j, a, np.r_[np.full(n, 0.01), np.zeros(len(edges))]


@lru_cache(None)
def inverse(n, edges, free):
    return np.linalg.pinv(system(n, edges)[3][:, free])


def link(cov, edges=NETWORK):
    """Fit variance floors via constrained least squares. Check KKT on each face."""
    n = cov.shape[-1]
    loading, i, j, a, floor = system(n, edges)
    d = cov[..., i, i] + cov[..., j, j] - 2 * cov[..., i, j]
    rhs = (d - a @ floor).reshape(-1, len(i))
    pending = np.arange(len(rhs))
    coef = np.zeros((len(rhs), len(floor)))
    for count in reversed(range(len(floor) + 1)):
        for free in combinations(range(len(floor)), count):
            vals = rhs[pending] @ inverse(n, edges, free).T
            valid = (vals >= -1e-10).all(1)
            if not valid.any():
                continue
            residual = vals @ a[:, free].T - rhs[pending]
            ok = valid & ((residual @ a) >= -1e-10).all(1)
            coef[np.ix_(pending[ok], free)] = np.maximum(vals[ok], 0)
            pending = pending[~ok]
            if not len(pending):
                theta = coef.reshape(*cov.shape[:-2], len(floor)) + floor
                return (loading * theta[..., None, :]) @ loading.T, theta
    raise ArithmeticError("no feasible variance fit")


def rule(cov, transfer=True):
    """Leave one coordinate hidden. With transfer, every row sums to one."""
    precision = np.linalg.inv(cov)
    if transfer:
        s = precision.sum(-1)
        precision = (
            precision - s[..., None, :] * s[..., :, None] / s.sum(-1)[..., None, None]
        )
    b = -precision / precision.diagonal(axis1=-1, axis2=-2)[..., None]
    ix = np.arange(b.shape[-1])
    b[..., ix, ix] = 0
    return b


def predict(readings, weights, target):
    """Does not require the hidden reading or a bulk measurement."""
    j = CELLS.index(target)
    keep = [i for i in range(weights.shape[-1]) if i != j]
    available = np.asarray([readings[CELLS[k]] for k in keep], float)
    if not np.isfinite(available).all():
        raise ValueError("invalid input")
    return float(available @ weights[j, keep])


def local(x):
    pred = np.zeros_like(x, dtype=float)
    for j, target in enumerate(x.T):
        z = np.delete(x, j, axis=1)
        for i in range(len(x)):
            train = np.arange(len(x)) != i
            b, offset = nested(z[train], target[train])
            pred[i, j] = z[i] @ b + offset
    return {"local": pred, "constant": (x.sum(0) - x) / (len(x) - 1)}


def template_rule(x, pattern, proportional=False):
    """Masked predictions for a fixed group profile, estimated using other cells only."""
    w = 1 - np.eye(5)
    if x.shape[-1] != 5 or pattern.shape[-1] != 5 or not np.isfinite(pattern).all():
        raise ValueError("invalid profile")
    rest = x @ w
    if proportional:
        denom = pattern @ w
        if np.any(denom == 0):
            raise ValueError("undefined scale")
        return rest * (pattern / denom)[..., None, :]
    return rest / 4 + (pattern - (pattern @ w) / 4)[..., None, :]
