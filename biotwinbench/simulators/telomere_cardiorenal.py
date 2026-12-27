"""Transport survival probabilities across surveys with refitted marker blocks.

This is a statistical extension of the aging simulator for research only.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

PENALTIES = (0.0001, 0.001, 0.005, 0.02, 0.1, 0.5)
BLOCKS = {
    "routine": (),
    "cystatin": (17,),
    "cardiac": (18, 19),
    "joint": (17, 18, 19),
    "linked": (17, 18, 19),
    "joint_ts": (17, 18, 19, 20),
    "linked_ts": (17, 18, 19, 20),
    "bnp": (17, 18),
    "troponin": (17, 19),
    "routine_ts": (20,),
}


def standardize(a, w):
    mean = np.average(a, axis=0, weights=w)
    sd = np.sqrt(np.average((a - mean) ** 2, axis=0, weights=w))
    return mean, np.where(sd > 1e-10, sd, 1.0)


def select(x, mode):
    a = x[:, list(range(17)) + list(BLOCKS[mode])].astype(float)
    if not np.isfinite(a).all() or np.any(a[:, 5:] <= 0):
        raise ValueError("Missing or invalid predictors")
    a[:, 5:] = np.log(a[:, 5:])
    if x.shape[1] == 30:
        extra = x[:, 22:].copy()
        if not np.isfinite(extra).all() or np.any(extra[:, :5] <= 0):
            raise ValueError("Missing comparison fields")
        extra[:, :5] = np.log(extra[:, :5])
        a = np.column_stack([a, extra])
    return a


def design(z, mode, flexible):
    parts = [z, z[:, [0, 2]] ** 2, z[:, 0:1] * z[:, 1:2]]
    if flexible:
        # No redundant squares for the three extra binary indicators.
        end = -3 if z.shape[1] == 17 + len(BLOCKS[mode]) + 8 else None
        parts.extend([z[:, 5:end] ** 2, z[:, 5:] * z[:, 0:1]])
    if mode == "linked":
        parts.append(z[:, 17:18] * z[:, 18:20].mean(1, keepdims=True))
    if mode == "linked_ts":
        parts.append(-z[:, 20:21] * z[:, 17:20])
    return np.column_stack(parts)


@dataclass
class Mapping:
    mode: str
    flexible: bool
    origin: np.ndarray
    spread: np.ndarray
    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, x, w, mode, flexible=True):
        a = select(x, mode)
        mean, sd = standardize(a, w)
        features = design((a - mean) / sd, mode, flexible)
        return cls(mode, flexible, mean, sd, *standardize(features, w))

    def transform(self, x):
        z = (select(x, self.mode) - self.origin) / self.spread
        return (design(z, self.mode, self.flexible) - self.mean) / self.sd


def solve(z, y, w, penalty, *, binary=True):
    """Minimize weighted mean loss with an unpenalized intercept."""
    n = len(z)
    if (
        np.shape(y) != (n,)
        or np.shape(w) != (n,)
        or not np.isfinite(w).all()
        or np.min(w) < 0
        or w.sum() <= 0
        or not np.isfinite(y).all()
        or not np.isfinite(z).all()
        or not penalty > 0
    ):
        raise ValueError("Invalid fit")
    w = w / w.sum()
    z = np.column_stack([np.ones(n), z])
    ridge = np.full(z.shape[1], float(penalty))
    ridge[0] = 0.0
    if not binary:
        return np.linalg.solve(z.T @ (w[:, None] * z) + np.diag(ridge), z.T @ (w * y))
    mu = w @ y
    if not 0 < mu < 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Need both event classes")
    beta = np.zeros_like(ridge)
    beta[0] = np.log(mu / (1 - mu))
    for _ in range(40):
        p = expit(z @ beta)
        grad = z.T @ (w * (p - y)) + ridge * beta
        if np.max(np.abs(grad)) < 1e-10:
            return beta
        hess = z.T @ ((w * p * (1 - p))[:, None] * z)
        hess.flat[:: len(beta) + 1] += ridge
        step = np.linalg.solve(hess, grad)
        beta -= step * min(1, 6 / max(np.max(np.abs(z @ step)), 1e-12))
    raise ArithmeticError("Ridge iteration failed")


def values(z, beta, binary=True):
    pred = beta[0] + z @ beta[1:]
    return expit(pred) if binary else pred


def folds(unit):
    ids, j = np.unique(unit, axis=0, return_inverse=True)
    if len(ids) < 5:
        raise ValueError("Fewer than five training clusters")
    return (np.random.default_rng(905).permutation(len(ids)) % 5)[j.reshape(-1)]


def tune(x, y, unit, mode, flexible=True, *, binary=True):
    """Choose regularization on training clusters only. Refit every transform."""
    err = np.zeros(len(PENALTIES))
    group = folds(unit)
    for k in range(5):
        keep = group != k
        w = np.ones(keep.sum())
        m = Mapping.fit(x[keep], w, mode, flexible)
        z = m.transform(x[keep])
        q = m.transform(x[~keep])
        for j, penalty in enumerate(PENALTIES):
            pred = values(q, solve(z, y[keep], w, penalty, binary=binary), binary)
            err[j] += np.sum((pred - y[~keep]) ** 2)
    return PENALTIES[err.argmin()]


def forecast(x, y, weight, test, mode, penalty, flexible=True, *, binary=True):
    use = weight > 0
    m = Mapping.fit(x[use], weight[use], mode, flexible)
    beta = solve(m.transform(x[use]), y[use], weight[use], penalty, binary=binary)
    return values(m.transform(test), beta, binary)


def survival(prob):
    """L2 isotonic projection at 5, 10 and 15 years. Return survival."""
    if (
        prob.ndim != 2
        or prob.shape[1] != 3
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
    ):
        raise ValueError("Expected three valid event probabilities")
    a, b, c = prob.T
    mean = (a + b + c) / 3
    low = np.minimum(np.minimum(a, (a + b) / 2), mean)
    high = np.maximum(np.maximum(c, (b + c) / 2), mean)
    return 1 - np.column_stack([low, np.clip(a + b + c - low - high, low, high), high])


def resample(units, reps, rng):
    ids, j = np.unique(units, axis=0, return_inverse=True)
    w = np.ones((reps, len(ids)))
    for s in np.unique(ids[:, 0]):
        k = np.flatnonzero(ids[:, 0] == s)
        m = len(k)
        if m > 1:
            w[:, k] = rng.multinomial(m - 1, np.full(m, 1 / m), size=reps) * (
                m / (m - 1)
            )
    return w[:, j.reshape(-1)]
