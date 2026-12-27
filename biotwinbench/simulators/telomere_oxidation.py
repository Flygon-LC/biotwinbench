"""One-step prediction of blood T/S change from oxidative and intestinal measurements."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

PENALTIES = 10.0 ** np.arange(-4, 3)
ORDERS = list(combinations(range(7), 4))
ENDPOINTS = ("log_ts", "length", "weight", "head", "mpo", "aat", "neopterin")
MODES = (
    "base",
    "oxidation",
    "gut",
    "two",
    "joint",
    "free",
    "markers",
    "base2",
    "markers2",
)


@dataclass(frozen=True)
class Panel:
    context: np.ndarray
    start: np.ndarray
    oxidation: np.ndarray
    sugar: np.ndarray
    change: np.ndarray
    blocks: np.ndarray

    @property
    def arm(self):
        return self.context[:, 4].astype(int)

    @property
    def signals(self):
        return np.column_stack([self.oxidation, self.start[:, 4:]])


def split(block, seed, n):
    labels, ix = np.unique(block, return_inverse=True)
    if len(labels) < n:
        raise ValueError("Too few distinct blocks")
    return (np.random.default_rng(seed).permutation(len(labels)) % n)[ix]


def scale(x):
    center = x.mean(0)
    sd = x.std(0)
    return center, np.where(sd > 1e-10, sd, 1.0)


def indexes(z, order=ORDERS[0]):
    if len(order) != 4 or len(set(order)) != 4 or not set(order) <= set(range(7)):
        raise ValueError("Invalid grouping")
    a = z[:, order].mean(1)
    b = z[:, [k for k in range(7) if k not in order]].mean(1)
    return np.column_stack(
        [a, b, (a + b) * 0.5 + 0.5 * np.maximum(a, 0) * np.maximum(b, 0)]
    )


def design(p, train, mode, order=ORDERS[0], urine=False, signal=None):
    base = np.column_stack([p.context, p.start[:, :4]])
    if urine:
        base = np.column_stack([base, p.sugar])
    if mode in ("base", "base2"):
        return base
    if mode in ("markers", "markers2"):
        return np.column_stack([base, p.signals])
    if mode in (
        "six",
        "six2",
        "six_ts",
        "six_ts2",
        "six_ox",
        "six_ox2",
        "six_both",
        "six_both2",
    ):
        base = np.column_stack([p.context, p.start[:, 1:]])
        if "_ox" in mode or "_both" in mode:
            base = np.column_stack([base, p.oxidation])
        if "_ts" in mode or "_both" in mode:
            base = np.column_stack([base, p.start[:, 0]])
        return base
    center, sd = scale(p.signals[train])
    matrix = p.signals if signal is None else signal
    z = indexes((matrix - center) / sd, order)
    take = {"oxidation": [0], "gut": [1], "two": [0, 1], "joint": [2], "free": [2]}[
        mode
    ]
    return np.column_stack([base, z[:, take]])


def standard(x, train, quad):
    if quad:
        mu, s = scale(x[train])
        u = (x - mu) / s
        a, b = np.triu_indices(x.shape[1])
        x = np.column_stack([u, u[:, a] * u[:, b]])
    mu, s = scale(x[train])
    return (x - mu) / s


def path(x, y, constrained=False):
    """Profile a single sign restriction exactly, separately per endpoint."""
    n, d = x.shape
    gram = x.T @ x / n
    rhs = x.T @ y / n
    b = np.linalg.solve(
        gram + PENALTIES[:, None, None] * np.eye(d),
        np.broadcast_to(rhs, (len(PENALTIES), *rhs.shape)),
    )
    if constrained:
        reduced = path(x[:, :-1], y)
        boundary = np.pad(reduced, ((0, 0), (0, 1), (0, 0)))
        b = np.where(b[:, -1:, :] > 0, boundary, b)
    return b


def forecast(p, train, test, mode, order=ORDERS[0], urine=False):
    if np.intersect1d(p.blocks[train], p.blocks[test]).size:
        raise ValueError("Shared blocks")
    y = p.change[:, 1:] if mode.startswith("six") else p.change[:, :1]
    folds = split(p.blocks[train], 51028, 4)
    cv = np.zeros((len(PENALTIES), y.shape[1]))
    for k in range(4):
        fit, hold = train[folds != k], train[folds == k]
        x = standard(design(p, fit, mode, order, urine), fit, mode.endswith("2"))
        mu = y[fit].mean(0)
        b = path(x[fit], y[fit] - mu, mode == "joint")
        cv += ((x[hold] @ b + mu - y[hold]) ** 2).sum(axis=1)
    idx = cv.argmin(0)
    raw = design(p, train, mode, order, urine)
    z = standard(raw, train, mode.endswith("2"))
    mu = y[train].mean(0)
    beta = path(z[train], y[train] - mu, mode == "joint")[idx, :, np.arange(len(idx))].T
    pred = z[test] @ beta + mu
    return pred, beta, idx


def permute(p, train, test, beta, pred, rng, n):
    """Exchange whole biomarker panels across test children in the same arm."""
    marker = design(p, train, "joint")[:, -1]
    _, sd = scale(marker[train])
    new = np.repeat(pred[:, 0][None, :], n, axis=0)
    for arm in np.unique(p.arm[test]):
        ids = np.where(p.arm[test] == arm)[0]
        v = marker[test[ids]]
        other = rng.permuted(np.broadcast_to(v, (n, len(v))), axis=1)
        new[:, ids] += (other - v) * beta[-1, 0] / sd
    return new
