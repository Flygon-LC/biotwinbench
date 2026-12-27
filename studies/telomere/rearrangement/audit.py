"""Separate checks using augmented least squares and a BFGS likelihood fit."""

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize
from scipy.special import expit


def check_rank(v):
    n = len(v)
    return np.array(
        [
            (np.count_nonzero(v < x) + 0.5 * np.count_nonzero(v == x)) / n - 0.5
            for x in v
        ]
    )


def build(v):
    s, t, h = [check_rank(v[:, j]) for j in (1, 3, 4)]
    return np.column_stack([s, check_rank(v[:, 2]), v[:, 2] > 0, h, t]), check_rank(
        v[:, 0]
    )


def ls(x, y, test, penalty):
    z = (x - x.mean(0)) / x.std(0)
    r = np.vstack([z, np.eye(z.shape[1]) * np.sqrt(penalty * len(x))])
    v = lstsq(r, np.r_[y - y.mean(), np.zeros(x.shape[1])])[0]
    return y.mean() + (test - x.mean(0)) @ (v / x.std(0))


def check(train, test, report):
    x, y = build(train)
    u, v = build(test)
    folds = np.random.default_rng(227041).permutation(len(y)) % 5
    for k, n in [("base", 3), ("host", 4), ("both", 5)]:

        def err(p, n=n):
            tot = 0.0
            for f in range(5):
                mask = folds != f
                pred = ls(x[mask, :n], y[mask], x[~mask, :n], p)
                tot += np.sum((y[~mask] - pred) ** 2)
            return tot

        p = min([0.01, 0.03, 0.1, 0.3, 1, 3], key=err)
        val = ls(x[:, :n], y, u[:, :n], p)
        if (
            abs(np.mean((v - val) ** 2) - report["mse"][k]) > 1e-7
            or report["models"][k]["p"] != p
        ):
            raise ValueError("Primary rank fit mismatch")


def check_time(spain, report):
    x, y = build(spain)
    keep = spain[:, 6] >= 0
    z = np.column_stack([x, spain[:, 7:], y])[keep]
    rows = spain[keep]
    f = np.random.default_rng(29552).permutation(len(z)) % 5
    pairs = [
        (i, j)
        for i, a in enumerate(rows)
        for j, b in enumerate(rows)
        if a[6] == 1 and a[5] < b[5]
    ]
    pred = []
    for g in {tuple(sorted((f[i], f[j]))) for i, j in pairs}:
        v = z[~np.isin(f, g)].std(0)
        u = z / np.where(v > 1e-10, v, 1)
        a = np.array([u[i] - u[j] for i, j in pairs if f[i] not in g and f[j] not in g])

        def objective(b, a=a):
            margin = a @ b
            return np.mean(
                np.logaddexp(0, -margin)
            ) + 0.15 * b @ b, 0.3 * b - a.T @ expit(-margin) / len(a)

        r = minimize(
            objective,
            np.zeros(z.shape[1]),
            method="BFGS",
            jac=True,
            options={"gtol": 1e-9},
        )
        if abs(r.jac).max() > 1e-6:
            raise ValueError("Independent solver failure")
        pred.extend(
            (u[i] - u[j]) @ r.x for i, j in pairs if tuple(sorted((f[i], f[j]))) == g
        )
    if (
        len(pred) != report["pairs"]
        or abs(-np.mean(np.log(expit(pred))) - report["loss"]["both"]) > 1e-6
    ):
        raise ValueError("Survival fit mismatch")
