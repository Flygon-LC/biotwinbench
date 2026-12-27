"""Sharp empirical minimax floor, using all cutoffs, with independent dual verification."""

import json

import numpy as np
from scipy.optimize import linprog

from .evaluate import ROOT, clean
from .limit import SEED, split


def fit(x, y):
    # Minimize infinity-norm error over every mixture of thresholds.
    # Solve the (small) dual LP, then certify by explicitly reconstructing a feasible mixture.
    n = len(y)
    rhs = np.r_[np.zeros(len(x)), 1.0]
    obj = np.r_[-y, y, 1.0]
    constraints = np.vstack((np.c_[x, -x, -np.ones(len(x))], np.r_[np.ones(2 * n), 0]))
    opt = linprog(obj, A_ub=constraints, b_ub=rhs, method="highs-ds")
    if not opt.success:
        raise ValueError("No minimax fit")
    w = opt.x[:n] - opt.x[n : 2 * n]
    bound = w @ y - max(0.0, np.max(x @ w))
    mix = -opt.ineqlin.marginals[:-1]
    mass = mix.sum()
    if mass > 1 + 1e-7 or mix.min() < -1e-7 or abs(w).sum() > 1 + 1e-7:
        raise ValueError("Invalid primal or dual weights")
    # Any remaining probability goes to the always-zero rule.
    mix = np.maximum(0.0, mix) / max(1.0, np.maximum(0.0, mix).sum())
    prediction = mix @ x
    error = abs(prediction - y).max()
    if abs(error - bound) > 1e-6:
        raise ValueError("Duality gap")
    return float(error)


def check(pairs, records):
    rng = np.random.default_rng(SEED)
    results = []
    for (a, b), rec in zip(pairs, records, strict=True):
        eligible = [i for i in range(len(a)) if min(len(a[i]), len(b[i])) >= 20]
        x, y = [[split(group[i], rng)[1] for i in eligible] for group in (a, b)]
        # Recompute the full matrix by weighted bins instead of searchsorted.
        grid = np.unique(np.concatenate(x))
        mat = np.stack(
            [
                np.bincount(np.searchsorted(grid, v), minlength=len(grid)).cumsum()
                / len(v)
                for v in x
            ],
            axis=1,
        )
        target = np.array([np.mean(v < rec["cutoff"]) for v in y])
        floor = fit(mat, target)
        if 2 * floor + 1e-6 < rec["gap"]:
            raise ValueError("Empirical floor below selected contrast")
        results.append(floor)
    return results


def run(data, hg, donors):
    r = json.loads((ROOT / "limit.json").read_text())
    return clean(
        {
            k: check(z, r[k]["records"])
            for k, z in {
                "near": [(data[3], data[4])],
                "far": [(data[3], data[5])],
                "repeat": hg,
                "donors": donors,
            }.items()
        }
    )
