"""Compare disjoint observations without using outcomes for selection."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

PENALTY = np.logspace(-3, 1, 5)


def scale(x):
    s = x.std(axis=0)
    return np.where(s > 1e-12, s, 1.0)


def match(x, group, high, limit=1.0, common=3):
    """Maximize eligible pair count, then minimize standardized squared distance."""
    x = np.asarray(x, float)
    high = np.asarray(high, bool)
    group = np.asarray(group)
    if (
        x.ndim != 2
        or not 0 < common <= x.shape[1]
        or group.shape != high.shape
        or high.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(limit)
        or limit < 0
    ):
        raise ValueError("Invalid matching data")
    a, b = np.flatnonzero(high), np.flatnonzero(~high)
    if min(len(a), len(b)) == 0:
        return np.empty((0, 2), int)
    w = (x - x.mean(axis=0)) / scale(x)
    u, v = w[a], w[b]
    eligible = (group[a, None] == group[b]) & (
        cdist(u[:, :common], v[:, :common], "chebyshev") <= limit
    )
    cost = cdist(u, v, "sqeuclidean") / x.shape[1]
    # Each forbidden match costs more than every finite match combined.
    cost[~eligible] = (1 + cost.max()) * (1 + min(cost.shape))
    i, j = linear_sum_assignment(cost)
    keep = eligible[i, j]
    return np.column_stack((a[i[keep]], b[j[keep]]))


def folds(n, pairs, seed):
    """Both members are a unit, other observations are singletons."""
    groups = np.arange(n)
    groups[pairs[:, 1]] = pairs[:, 0]
    ids, inv = np.unique(groups, return_inverse=True)
    if len(ids) < 5:
        raise ValueError("Too few groups")
    return (np.random.default_rng(seed).permutation(len(ids)) % 5)[inv]


def grids(train, test):
    mu, s = train.mean(0), scale(train)
    a, b = (train - mu) / s, (test - mu) / s
    i, j = np.triu_indices(a.shape[1])
    for u, v in [(a, b), (np.c_[a, a[:, i] * a[:, j]], np.c_[b, b[:, i] * b[:, j]])]:
        m, r = u.mean(0), scale(u)
        u, v = (u - m) / r, (v - m) / r
        yield u @ u.T, v @ u.T
    ka = cdist(a, a, "sqeuclidean") / a.shape[1]
    kb = cdist(b, a, "sqeuclidean") / a.shape[1]
    for f in [0.25, 1, 4]:
        yield np.exp(-ka * f), np.exp(-kb * f)


def candidates(x, y, t):
    """Unpenalized intercept plus five centered kernel ridge paths."""
    out = [np.full((len(t), 1), y.mean())]
    for k, b in grids(x, t):
        col = k.mean(0)
        k = k - col - col[:, None] + col.mean()
        b = b - col - b.mean(1, keepdims=True) + col.mean()
        val, q = np.linalg.eigh(k)
        coef = (q.T @ (y - y.mean()))[:, None] / (
            np.maximum(val, 0)[:, None] + len(x) * PENALTY
        )
        out.append(y.mean() + (b @ q) @ coef)
    return np.column_stack(out)


def crossfit(x, y, pairs, seed):
    """Return out-of-fold predictions from independently tuned control and signal fits."""
    outer = folds(len(y), pairs, seed)
    results = np.empty(len(y))
    selected = []
    for j in range(5):
        train = np.flatnonzero(outer != j)
        test = outer == j
        remap = np.full(len(y), -1)
        remap[train] = np.arange(len(train))
        inner_pairs = remap[pairs[outer[pairs[:, 0]] != j]]
        inner = folds(len(train), inner_pairs, seed + 1000 + j)
        loss = 0
        for k in range(5):
            a, b = train[inner != k], train[inner == k]
            loss = loss + np.sum(
                (candidates(x[a], y[a], x[b]) - y[b, None]) ** 2, axis=0
            )
        winner = int(np.argmin(loss))
        results[test] = candidates(x[train], y[train], x[test])[:, winner]
        selected.append(winner)
    return results, selected
