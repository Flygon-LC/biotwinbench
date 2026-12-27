"""Train-only logistic prediction of a concurrent telomeric assay. No clinical use."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

SUBSETS = {"content": (0,), "activity": (1,), "both": (0, 1)}
GRID = [(degree, penalty) for degree in (1, 2) for penalty in (0.1, 1.0, 10.0, 100.0)]


def design(x, center, scale, degree):
    z = (x - center) / scale
    if degree == 2:
        i, j = np.triu_indices(z.shape[1])
        z = np.column_stack([z, z[:, i] * z[:, j]])
    return np.column_stack([np.ones(len(z)), z])


@dataclass(frozen=True)
class Fit:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    degree: int

    def predict(self, x):
        return expit(design(x, self.center, self.scale, self.degree) @ self.coef)


def fit(x, y, degree=1, penalty=1.0):
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or set(y) != {0, 1}
        or degree not in (1, 2)
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError(
            "Need a finite design, binary outcomes of both classes and positive penalty"
        )
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1
    a = design(x, center, scale, degree)
    b = np.zeros(a.shape[1])
    b[0] = logit(y.mean())
    reg = np.diag([0.0] + [penalty] * (len(b) - 1))

    def loss(c):
        t = a @ c
        return (np.logaddexp(0, t) - y * t).sum() + 0.5 * c @ reg @ c

    for _ in range(80):
        p = expit(a @ b)
        grad = a.T @ (p - y) + reg @ b
        if np.max(abs(grad)) < 1e-8:
            break
        delta = np.linalg.solve((a.T * (p * (1 - p))) @ a + reg, grad)
        if delta @ grad < 1e-14:
            break
        old = loss(b)
        for _ in range(30):
            if loss(b - delta) <= old + 1e-13:
                break
            delta *= 0.5
        else:
            raise ArithmeticError("Line search failed")
        b -= delta
    else:
        raise ArithmeticError("No convergence")
    return Fit(center, scale, b, degree)


def folds(groups):
    for name in np.unique(groups):
        test = groups == name
        yield name, ~test, test


def outside(x, y, groups, params=(1, 1.0)):
    result = np.full(len(y), np.nan)
    for _, train, test in folds(groups):
        result[test] = fit(x[train], y[train], *params).predict(x[test])
    if not np.isfinite(result).all():
        raise ValueError("Incomplete predictions")
    return result


def choose(x, y, groups):
    return min(GRID, key=lambda param: np.mean((y - outside(x, y, groups, param)) ** 2))


def predict(x, y, groups, tune=False):
    """Hold out categories. The validation procedure never receives outer outcomes."""
    out = {"prevalence": np.empty(len(y)), **{k: np.empty(len(y)) for k in SUBSETS}}
    settings = {}
    for name, train, test in folds(groups):
        out["prevalence"][test] = y[train].mean()
        settings[str(name)] = {}
        for k, columns in SUBSETS.items():
            data = x[:, columns]
            args = choose(data[train], y[train], groups[train]) if tune else (1, 1.0)
            out[k][test] = fit(data[train], y[train], *args).predict(data[test])
            settings[str(name)][k] = list(args)
    return out, settings
