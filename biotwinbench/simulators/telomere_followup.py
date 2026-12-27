"""Training-only models of signed change at the next visit, with grouped folds."""

import hashlib
from dataclasses import dataclass

import numpy as np

PENALTIES = np.array([0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])


def partition(groups, salt="wash-growth-1/"):
    unique = sorted(
        set(groups), key=lambda key: hashlib.sha256((salt + str(key)).encode()).digest()
    )
    if len(unique) < 5:
        raise ValueError("need at least five groups")
    lookup = {k: i % 5 for i, k in enumerate(unique)}
    return np.array([lookup[k] for k in groups])


def scale(x):
    sd = np.std(x, axis=0)
    return x.mean(axis=0), np.where(sd > 1e-10, sd, 1.0)


def expand(x, nonlinear):
    if not nonlinear:
        return x
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack([x, x[:, i] * x[:, j]])


@dataclass
class ChangeModel:
    mean: np.ndarray
    sd: np.ndarray
    center: np.ndarray
    spread: np.ndarray
    nonlinear: bool
    intercept: float
    coef: np.ndarray

    @classmethod
    def path(cls, x, y, nonlinear):
        if (
            x.ndim != 2
            or y.shape != (len(x),)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("invalid training set")
        m, s = scale(x)
        a = expand((x - m) / s, nonlinear)
        center, spread = scale(a)
        a = (a - center) / spread
        # SVD gives the full penalty path without normal-equation conditioning.
        u, d, vt = np.linalg.svd(a, full_matrices=False)
        b = ((u.T @ (y - y.mean())) * d)[:, None] / (
            d[:, None] ** 2 + len(x) * PENALTIES
        )
        return cls(m, s, center, spread, nonlinear, float(y.mean()), vt.T @ b)

    def predict(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("invalid baseline matrix")
        a = expand((x - self.mean) / self.sd, self.nonlinear)
        return self.intercept + ((a - self.center) / self.spread) @ self.coef

    @classmethod
    def fit(cls, x, y, groups, nonlinear=False, salt="wash-inner-1/"):
        if len(groups) != len(x):
            raise ValueError("group count mismatch")
        folds = partition(groups, salt)
        losses = np.zeros(len(PENALTIES))
        for f in range(5):
            val = folds == f
            model = cls.path(x[~val], y[~val], nonlinear)
            losses += np.sum((model.predict(x[val]) - y[val, None]) ** 2, axis=0)
        model = cls.path(x, y, nonlinear)
        model.coef = model.coef[:, losses.argmin()]
        return model


def select_transition(x, y, groups):
    """Jointly select functional form and penalty, without touching evaluation rows."""
    folds = partition(groups, "creles-inner/")
    risks = np.zeros((2, len(PENALTIES)))
    for flag in (0, 1):
        for f in range(5):
            val = folds == f
            m = ChangeModel.path(x[~val], y[~val], bool(flag))
            risks[flag] += np.sum((m.predict(x[val]) - y[val, None]) ** 2, axis=0)
    flag, j = np.unravel_index(np.argmin(risks), risks.shape)
    m = ChangeModel.path(x, y, bool(flag))
    m.coef = m.coef[:, j]
    return m
