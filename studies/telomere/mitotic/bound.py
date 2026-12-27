"""A finite-sample lower bound over all common monotone growth curves."""

import math
from fractions import Fraction
from hashlib import sha256

import numpy as np

from .evaluate import HERE, m, sources

PLAN = "f49ebe377b991155797960d01d7872db1f0123f5d937f1cf5a8f305cf2f33ee4"


def rational_weights(d):
    starts = np.flatnonzero(d.first)
    stops = np.r_[starts[1:], len(d.first)]
    n = np.bincount(np.unique(d.groups, return_inverse=True)[1][starts])
    groups = np.unique(d.groups, return_inverse=True)[1]
    return [
        Fraction(1, int(d.n * n[groups[i]] * (j - i)))
        for i, j in zip(starts, stops, strict=True)
        for _ in range(i, j)
    ]


def certify(order, y, weights, left, right, multipliers):
    # Exact dual check. Index i must have fitted response <= that at j.
    n = len(y)
    if len(weights) != n or sum(weights) != 1 or min(weights) <= 0:
        raise ValueError("Weights")
    flow = [Fraction(0)] * n
    for i, j, u in zip(left, right, multipliers, strict=True):
        if u < 0 or not np.isfinite(u) or not order[i, j]:
            raise ValueError("Invalid certificate")
        if u:
            flow[i] += Fraction(float(u))
            flow[j] -= Fraction(float(u))
    obs = [Fraction(float(v)) for v in y]
    lower = sum(
        2 * r * t - r * r / w for r, t, w in zip(flow, obs, weights, strict=True)
    )
    trial = [t - r / w for r, t, w in zip(flow, obs, weights, strict=True)]
    feasible = [max(trial[i] for i in np.flatnonzero(order[:, j])) for j in range(n)]
    if any(feasible[i] > feasible[j] for i, j in zip(*np.where(order), strict=True)):
        raise ValueError("Infeasible order")
    upper = sum(
        w * (q - t) ** 2 for q, t, w in zip(feasible, obs, weights, strict=True)
    )
    if lower > upper:
        raise ArithmeticError("Duality")
    return max(0.0, math.nextafter(float(lower), -math.inf)), math.nextafter(
        float(upper), math.inf
    )


def optimal(coords, y, weights):
    from scipy.optimize import nnls

    if not np.isfinite(coords).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite panel")
    n = len(y)
    order = (coords[:, None, :] <= coords[None, :, :]).all(axis=2)
    # Only violated inequalities can carry a useful multiplier in this full transitive graph.
    i, j = np.where(order & (y[:, None] > y[None, :]))
    if len(i):
        root = np.sqrt(np.asarray(weights, float))
        A = np.zeros((n, len(i)))
        A[i, np.arange(len(i))] = 1 / root[i]
        A[j, np.arange(len(i))] = -1 / root[j]
        u = nnls(A, root * y, maxiter=100 * n)[0]
    else:
        u = []
    lo, hi = certify(order, y, weights, i, j, u)
    if hi - lo > 1e-9 * max(hi, 1e-8):
        raise ArithmeticError("Bounds failed to meet")
    return {
        "lower": lo,
        "upper": hi,
        "comparisons": int(order.sum() - n),
        "nonzero": int(np.count_nonzero(u)),
    }


def one(ds, j, names=(1, 2, 3)):
    features = ds.design[:, [3, 2, 0]].copy()
    features[:, 1] *= -1
    y = ds.actual[:, j] * (1 if j == 0 else -1)
    w = rational_weights(ds)
    fit = m.local(ds, j) * (1 if j == 0 else -1)
    local = sum(
        a * (Fraction(float(t)) - Fraction(float(p))) ** 2
        for a, t, p in zip(w, y, fit, strict=True)
    )
    r = {"local": float(local)}
    for k in names:
        z = optimal(features[:, :k], y, w)
        z["strictly_above_local"] = bool(z["lower"] > local)
        r[str(k)] = z
    return r


def build(folder):
    if sha256((HERE / "BOUND.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Protocol mismatch")
    (_, dst, _, _), _ = sources.joined(sources.cache(folder))
    test = m.History.make(dst)
    result = {"plan": PLAN}
    for j, name in enumerate(("divisions", "methylation")):
        scores = one(test, j)
        subs = [one(a, j, (2,)) for a, _ in test.split()]
        values = [s["2"]["lower"] / s["local"] for s in subs]
        scores["omissions"] = {
            "low": min(values),
            "high": max(values),
            "worse": sum(v > 1 for v in values),
        }
        result[name] = scores
    return result


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
