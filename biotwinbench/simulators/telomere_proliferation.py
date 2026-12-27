"""Baseline expression to later proliferation rank. No test labels during fitting."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

GRID = (0.0, 0.1, 1.0, 10.0)
FAMILIES = {
    "start": ["start"],
    "cycle": ["cycle"],
    "minus_receptor": ["cycle", "whole"],
    "control": ["cycle", "whole", "receptor"],
    "panels": ["cycle", "whole", "receptor", "panels"],
    "link": ["cycle", "whole", "receptor", "panels", "link"],
    "curve": ["cycle", "whole", "receptor", "panels", "curve"],
    "both": ["cycle", "whole", "receptor", "panels", "curve", "link"],
}


def gram(x, n, ids):
    a = x[:, ids]
    return a @ a[:n].T / len(ids)


def press(k, y):
    """Exact leave-one-out errors with an unpenalized intercept."""
    inv = cho_solve(
        cho_factor(k + np.eye(len(y)), check_finite=False),
        np.eye(len(y)),
        check_finite=False,
    )
    v = inv.sum(1)
    q = inv - np.outer(v, v) / v.sum()
    return (q @ y) / np.diag(q)


def best(blocks, y):
    n = len(y)
    scores = {}

    def cv(names, weights):
        key = tuple(sorted((g, w) for g, w in zip(names, weights, strict=True) if w))
        if key not in scores:
            total = sum((blocks[g][:n] * w for g, w in key), start=np.zeros((n, n)))
            scores[key] = np.mean(press(total, y) ** 2)
        return scores[key]

    out = {}
    for model, names in FAMILIES.items():
        w = min(product(GRID, repeat=len(names)), key=lambda v: cv(names, v))
        out[model] = dict(zip(names, w, strict=True))
    return out


def combine(blocks, w):
    return sum(blocks[g] * v for g, v in sorted(w.items()))


def forecast(kernel, y, idx=None):
    n = len(y)
    if idx is None:
        idx = np.arange(n)
    k = kernel[np.ix_(idx, idx)]
    ab = cho_solve(
        cho_factor(k + np.eye(len(idx))), np.stack([y[idx], np.ones(len(idx))], 1)
    )
    bias = ab[:, 0].sum() / ab[:, 1].sum()
    return bias + kernel[n:, idx] @ (ab[:, 0] - bias * ab[:, 1])
