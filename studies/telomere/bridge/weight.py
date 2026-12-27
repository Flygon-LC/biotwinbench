"""Oracle upper limit and separate least-squares check on a common signal weight."""

from hashlib import sha256

import numpy as np
from scipy.optimize import minimize_scalar

from .align import HERE, m, panel, read, split, subset, target

PLAN = "0d9776a2b5715aab4682b4a3eb40838f639f4d4fa75e889f6852fc9284c992b1"


def truth(q, kind):
    return q.rates()[:, 2] if kind == "transformed" else target(q, kind == "magnitude")


def coefficients(a, b, z, kind, seed=6001):
    dx, dy = [q.designs(z, kind != "transformed") for q in (a, b)]
    f = (np.random.default_rng(seed).permutation(a.size) % 5)[a.person]
    y, t = truth(a, kind), truth(b, kind)

    def fit(i):
        w = a.weights((np.arange(a.size) != i).astype(float))
        base, linked = (
            m.predict(dx[k], dy[k], y, a.person, w, fixed=f)[0]
            for k in ("history", "identity")
        )
        err, delta = t - base, linked - base
        return np.array(
            [
                np.bincount(b.person, b.weights() * v)
                for v in (err**2, 2 * err * delta, delta**2)
            ]
        )

    parts = fit(-1)
    full = parts.sum(1)
    per_train = np.stack([fit(i).sum(1) for i in range(a.size)])
    per_test = full - parts.T

    def terms(c):
        return c[:, 1:] * 100 / c[:, 0, None]

    return terms(per_train), terms(per_test), terms(full[None, :])


def reference(a, b, z, kind, fold, include):
    # Recreate the numeric and quadratic design without the fitted path code.
    def fields(r):
        vals = r.values[:, :2]
        if kind == "transformed":
            vals = np.arcsinh(vals / 0.005)
        dt = r.times[:, 1] - r.times[:, 0]
        return np.c_[
            r.times[:, 1], dt, vals[:, 1], vals[:, 0], (vals[:, 1] - vals[:, 0]) / dt
        ]

    numeric = np.vstack([fields(a), fields(b)])
    group = np.eye(len(z))[np.r_[a.group, b.group]]
    y = truth(a, kind)
    w = 1 / np.bincount(a.person)[a.person]

    def path(use, test):
        idx = np.flatnonzero(use)
        wt = w[idx] / sum(w[idx])

        def std(x):
            offset = x - np.average(x[idx], weights=wt, axis=0)
            sd = np.average(offset[idx] ** 2, weights=wt, axis=0) ** 0.5
            return np.where(sd > 1e-10, offset / np.maximum(sd, 1e-10), 0.0)

        x = std(numeric)
        mean = np.average(y[idx], weights=wt)
        pred = [np.full(len(test), mean)]
        for degree in (1, 2):
            cols = list(x.T)
            if include:
                cols.extend(group.T)
            if degree == 2:
                cols.extend(u * v for j, u in enumerate(x.T) for v in x.T[j:])
                if include:
                    cols.extend(u * v for u in x.T for v in group.T)
            mat = std(np.stack(cols, axis=1))
            xt = mat[idx] * np.sqrt(wt[:, None])
            yt = (y[idx] - mean) * np.sqrt(wt)
            for penalty in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
                coef = np.linalg.lstsq(
                    np.vstack([xt, np.sqrt(penalty) * np.eye(len(cols))]),
                    np.r_[yt, np.zeros(len(cols))],
                    rcond=None,
                )[0]
                pred.append(mean + mat[test] @ coef)
        return np.stack(pred, axis=1)

    scores = np.zeros(13)
    for k in range(5):
        ids = np.flatnonzero(fold == k)
        scores += np.sum(
            w[ids, None] * (path(fold != k, ids) - y[ids, None]) ** 2, axis=0
        )
    return path(np.ones(len(y), bool), np.arange(len(y), len(numeric)))[
        :, np.argmin(scores)
    ]


def envelope(rows):
    linear, quadratic = rows.T

    def worst(t):
        return float(np.min(t * linear - t * t * quadratic))

    opt = minimize_scalar(
        lambda w: -worst(w),
        bounds=(0.0, 1.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    w = max([0.0, 1.0, opt.x], key=worst)
    grid = np.linspace(0, 1, 10001)
    val = np.min(linear[:, None] * grid - quadratic[:, None] * grid**2, axis=0)
    error = float(np.max(np.maximum(abs(linear), abs(linear - 2 * quadratic))) / 20000)
    if not -1e-8 <= worst(w) - val.max() <= error + 1e-8:
        raise ValueError("Grid check failed")
    return {
        "weight": float(w),
        "best_minimum": worst(w),
        "linear_minimum": float(min(linear)),
        "half": worst(0.5),
        "full": worst(1.0),
        "grid": float(val.max()),
        "grid_bound": error,
    }


def build(folder, download=False):
    if sha256((HERE / "WEIGHT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    keys, z, people = read(folder, download)
    a, b = [panel(r, keys) for r in people]
    out = {"plan": PLAN}
    for kind in ("change", "magnitude", "transformed"):
        left = coefficients(a, b, z, kind)
        right = coefficients(b, a, z, kind)
        rows = np.array([np.vstack(left), np.vstack([right[1], right[0], right[2]])])
        gains = rows[:, :, 0] - rows[:, :, 1]
        worst = np.argmin(gains[:, :-1].mean(0))
        both = np.flatnonzero(gains[:, :-1].max(0) < 0)
        # Rebuild the worst average and every reversal for the two raw outcomes.
        check = [worst, -1]
        if kind != "transformed":
            check.extend(both.tolist())
        for j in set(check):
            ma = a.person != j
            mb = b.person != j - a.size
            aa, bb = subset(a, ma), subset(b, mb)
            for k, (q, r, f) in enumerate(
                [(aa, bb, split(a)[ma]), (bb, aa, split(b)[mb])]
            ):
                costs = [
                    r.weights()
                    @ ((truth(r, kind) - reference(q, r, z, kind, f, inc)) ** 2)
                    for inc in [False, True]
                ]
                np.testing.assert_allclose(
                    100 * (1 - costs[1] / costs[0]), gains[k, j], rtol=1e-7, atol=1e-7
                )
        out[kind] = {
            "actual": gains[:, -1].tolist(),
            "worst_single_average": gains[:, worst].tolist(),
            "both_negative": len(both),
            "verified": len(set(check)),
            "single_reversal": gains[:, both[0]].tolist() if len(both) == 1 else None,
            "worst": envelope(rows.reshape(-1, 2)),
            "average": envelope(rows.mean(0)),
        }
    return out
