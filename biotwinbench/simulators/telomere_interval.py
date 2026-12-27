"""Predict the next within-batch transcript rank from a baseline panel.

The only future data passed to fit are training responses. Matrices contain
the training rows first, followed by unlabelled baseline profiles.
"""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

GRID = list(product([0.0, 0.1, 1.0, 10.0], repeat=4))


def neighbors(genes, coords, anchor, target):
    arm, start = coords[anchor]
    same = [i for i, g in enumerate(genes) if g != target and coords[g][0] == arm]
    near = [i for i in same if abs(coords[genes[i]][1] - start) <= 10_000_000]
    if not near:
        raise ValueError("empty neighborhood")
    return same, near


def kernel(x, n, subset):
    z = x[:, subset]
    return (z @ z[:n].T) / z.shape[1]


def profile(x, own, rows):
    """Fifty largest absolute training correlations, with stable tie order."""
    z = x[rows] - x[rows].mean(0)
    denom = np.linalg.norm(z, axis=0)
    scores = np.abs(z[:, own] @ z) / np.where(denom > 0, denom, np.inf)
    scores[own] = -1
    return np.argsort(-scores, kind="stable")[:50]


def design(x, n, genes, coords, target, anchor, index, background):
    j = genes.index(target)
    if np.any(~np.isfinite(x)):
        raise ValueError("nonfinite predictors")
    a, b = neighbors(genes, coords, anchor, target)
    u = np.column_stack([np.ones(len(x)), x[:, j]])
    whole = (background - np.outer(x[:, j], x[:n, j])) / (len(genes) - 1)
    return u, [whole, kernel(x, n, index), kernel(x, n, a), kernel(x, n, b)]


def predict(u, blocks, y, train, weights):
    """Generalized least squares for unpenalized terms, then kernel ridge."""
    if len(weights) != 4 or min(weights) < 0 or not np.isfinite(weights).all():
        raise ValueError("invalid weights")
    if not np.isfinite(y).all() or max(train) >= len(y):
        raise ValueError("invalid training labels")
    active = [v * k for v, k in zip(weights, blocks, strict=True) if v]
    if not active:
        return u @ np.linalg.lstsq(u[train], y[train], rcond=None)[0]
    k = sum(active)[:, train]
    a = k[train].copy()
    a.flat[:: len(train) + 1] += 1
    inv = cho_solve(
        cho_factor(a, check_finite=False),
        np.column_stack((u[train], y[train])),
        check_finite=False,
    )
    moment = u[train].T @ inv
    beta = np.linalg.solve(moment[:, :2], moment[:, 2])
    return u @ beta + k @ (inv[:, 2] - inv[:, :2] @ beta)


def tune(x, y, targets, genes, coords, background):
    n = len(y)
    folds = np.array_split(np.random.default_rng(4701).permutation(n), 5)
    loss = np.zeros(len(GRID))
    for val in folds:
        train = np.setdiff1d(np.arange(n), val)
        for j, g in enumerate(targets):
            idx = profile(x, genes.index(g), train)
            u, blocks = design(x[:n], n, genes, coords, g, g, idx, background[:n])
            for i, w in enumerate(GRID):
                pred = predict(u, blocks, y[:, j], train, w)
                loss[i] += np.sum((y[val, j] - pred[val]) ** 2)
    return {
        k: min(
            (w for w in GRID if not any(w[length:])), key=lambda w: loss[GRID.index(w)]
        )
        for k, length in zip(
            ("own", "whole", "correlation", "mapped"), (0, 1, 2, 4), strict=True
        )
    }


def neighborhood_matrix(genes, loc):
    """Leave the target out, including on small chromosome arms."""
    from scipy.sparse import csr_matrix

    arm = np.array([loc[g][0] for g in genes])
    pos = np.array([loc[g][1] for g in genes])
    ii = []
    jj = []
    aa = []
    nn = []
    for a in sorted(set(arm)):
        ids = np.flatnonzero(arm == a)
        for j in ids:
            v = ids[ids != j]
            if not len(v):
                continue
            weights = np.zeros(len(v))
            take = np.argsort(abs(pos[v] - pos[j]), kind="stable")[:20]
            weights[take] = 1 / len(take)
            ii.extend(v)
            jj.extend([j] * len(v))
            aa.extend([1 / len(v)] * len(v))
            nn.extend(weights)
    out = []
    for w in [aa, nn]:
        m = csr_matrix((w, (jj, ii)), shape=(len(genes),) * 2)
        m.eliminate_zeros()
        out.append(m)
    return out


def shared_features(train, y, x):
    """Independent ridge regressions in a single solve, plus coexpression."""
    from scipy.sparse import csr_matrix

    if not np.isfinite(y).all():
        raise ValueError("training outcomes must be observed")
    n, p = train.shape
    z = train - train.mean(0)
    t = x - train.mean(0)
    offset = y.mean(0)
    labels = y - offset
    own = t * ((z * labels).sum(0) / (z * z).sum(0)) + offset
    chol = cho_factor(np.eye(n) + z @ z.T / p)
    sol = cho_solve(chol, labels)
    inv = cho_solve(chol, z)
    beta = (z * sol).sum(0) / (z * inv).sum(0)
    test = t @ z.T / p
    plain = test @ sol + offset
    free = plain + (t - test @ inv) * beta
    unit = z / np.maximum(np.linalg.norm(z, axis=0), 1e-10)
    idx = []
    sign = []
    for start in range(0, p, 200):
        s = unit[:, start : start + 200].T @ unit
        s[np.arange(len(s)), np.arange(start, start + len(s))] = 0
        # Round before selecting to make ties stable across BLAS builds.
        score = np.abs(s).round(10)
        score[np.arange(len(s)), np.arange(start, start + len(s))] = -1
        # Keep deterministic feature order even if the 100th score is tied.
        top = np.argpartition(-score, 99, axis=1)[:, :100]
        top.sort(axis=1)
        values = np.take_along_axis(score, top, axis=1)
        order = np.take_along_axis(
            top, np.argsort(-values, axis=1, kind="stable"), axis=1
        )
        for i in np.flatnonzero((score >= values.min(1)[:, None]).sum(1) > 100):
            order[i] = np.argsort(-score[i], kind="stable")[:100]
        idx.append(order)
        sign.append(np.sign(np.take_along_axis(s, order, axis=1)))
    idx = np.vstack(idx)
    sign = np.vstack(sign)

    def average(k):
        w = csr_matrix(
            (sign[:, :k].flatten() / k, idx[:, :k].flatten(), np.arange(p + 1) * k),
            shape=(p, p),
        )
        return (w @ x.T).T

    return np.stack(
        [np.ones_like(x), x, own, plain, free, average(10), average(100)], axis=2
    )
