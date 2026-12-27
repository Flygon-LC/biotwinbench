"""Regularized order forecasts across cohorts. Rows are baseline measurements."""

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy.special import expit

PENALTIES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
INTERACTION = (5, 6)


def standardize(x):
    v = np.asarray(x, dtype=float)
    if not np.isfinite(v).all() or v.std() < 1e-12:
        raise ValueError("Uninformative measurement")
    return (v - v.mean()) / v.std()


@dataclass
class Study:
    demo: np.ndarray
    panels: np.ndarray
    time: np.ndarray
    status: np.ndarray

    def __post_init__(self):
        n = len(self.time)
        if (
            self.demo.shape != (n, 2)
            or self.panels.shape != (n, 7)
            or self.status.shape != (n,)
            or self.time.shape != (n,)
            or not np.isfinite(
                np.column_stack([self.demo, self.panels, self.time, self.status])
            ).all()
            or (self.time < 0).any()
            or not np.isin(self.status, [0, 1]).all()
        ):
            raise ValueError("Malformed study")
        self.i, self.j = np.where(
            (self.time[:, None] < self.time[None, :]) & (self.status[:, None] == 1)
        )
        if not len(self.i):
            raise ValueError("No comparable pairs")
        self.folds = np.random.default_rng(261225).permutation(n) % 5

    def features(self, model, link=INTERACTION, permutation=None):
        x = self.panels

        def product(pair):
            i, j = pair
            return standardize(x[:, i] * x[:, j])

        if model == "demo":
            return self.demo
        if model == "immune":
            return np.column_stack([self.demo, x[:, :3]])
        if model in ("no_shelterin", "no_polymerase"):
            return np.column_stack(
                [self.demo, np.delete(x, 5 if model == "no_shelterin" else 6, axis=1)]
            )
        columns = [self.demo, x]
        if model in ("flex", "flex_link"):
            columns.extend(
                product(t)
                for t in combinations_with_replacement(range(7), 2)
                if t != link
            )
        if model in ("link", "flex_link"):
            if permutation is None:
                columns.append(product(link))
            else:
                columns.append(standardize(x[:, link[0]] * x[permutation, link[1]]))
        elif model not in ("add", "flex"):
            raise ValueError("Unknown model")
        return np.column_stack(columns)

    def pairs(self, *args, **kw):
        x = self.features(*args, **kw)
        return x[self.i] - x[self.j]

    def weights(self, counts=None):
        if counts is None:
            return np.ones(len(self.i))
        return counts[self.i] * counts[self.j]


def fit(x, w, penalty):
    if w.sum() <= 0 or penalty <= 0:
        raise ValueError("No training support or penalty")
    v = w / w.sum()
    b = np.zeros(x.shape[1])
    eye = np.eye(len(b)) * penalty
    for _ in range(50):
        p = expit(-(x @ b))
        h = eye + (x.T * (v * p * (1 - p))) @ x
        step = np.linalg.solve(h, x.T @ (v * p) - penalty * b)
        b += step
        if abs(step).max() < 1e-9:
            return b
    raise ArithmeticError("Fit did not converge")


def loss(v):
    return np.logaddexp(0.0, -v)


def build(train, kind, perms=None, link=INTERACTION):
    out = []
    for u, st in enumerate(train):
        x = st.pairs(kind, link, None if perms is None else perms[u])
        out.append((st, x, st.folds[st.i], st.folds[st.j]))
    return out


def tune(designs, counts=None):
    """Select regularization within the training cohorts. Keep pairs grouped."""
    counts = counts if counts is not None else [None] * len(designs)
    weights = [d[0].weights(c) for d, c in zip(designs, counts, strict=True)]

    def combine(fold=None):
        data = []
        wt = []
        for w, (_, x, i, j) in zip(weights, designs, strict=True):
            keep = w > 0
            if fold is not None:
                keep &= (i != fold) & (j != fold)
            if not keep.any():
                raise ValueError("Empty training fold")
            data.append(x[keep])
            wt.append(w[keep] / w[keep].sum())
        return np.vstack(data), np.concatenate(wt)

    err = np.zeros((len(weights), len(PENALTIES)))
    totals = np.zeros(len(weights))
    for fold in range(5):
        x, w = combine(fold)
        b = np.column_stack([fit(x, w, p) for p in PENALTIES])
        for k, (v, (_, t, i, j)) in enumerate(zip(weights, designs, strict=True)):
            keep = (i == fold) & (j == fold)
            err[k] += v[keep] @ loss(t[keep] @ b)
            totals[k] += v[keep].sum()
    if (totals == 0).any():
        raise ValueError("No validation pairs")
    choice = PENALTIES[np.argmin((err / totals[:, None]).mean(axis=0))]
    return fit(*combine(), choice), choice
