"""Cystatin C and leukocyte TRF moments in Zhang et al., 10.1007/s12603-017-0905-4."""

from itertools import product
from math import ceil, floor, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.stats import t as student

N = 80
# T = TRF, Y = cystatin C. Final minus initial changes are D and E.
# r and two-sided p, in the same order as the corresponding tables.
# T2 T0:Y0, T1:Y1. T3 D:T0, D:T1. T4 D:Y0, D:Y1, D:E. T5 E:T0, E:T1.
R = np.array([-0.219, -0.433, -0.495, -0.234, 0.202, 0.232, 0.068, -0.331, -0.348])
P = np.array([0.051, 0.000, 0.000, 0.037, 0.072, 0.038, 0.552, 0.003, 0.002])


def _limits(use_p):
    lo, hi = R - 0.0005, R + 0.0005
    if use_p:

        def inverse(p):
            q = student.isf(p / 2, N - 2)
            return np.sqrt(1 / (1 + (N - 2) / q**2))

        limits = np.sign(R) * inverse(np.maximum([P - 0.0005, P + 0.0005], 0))
        lo = np.maximum(lo, limits.min(0))
        hi = np.minimum(hi, limits.max(0))
        if np.any(lo > hi):
            raise ValueError("Incompatible correlation and p-value")
    return np.column_stack((lo, hi))


def _bounds(use_p):
    """Conservative outer bounds from the printed rounding intervals."""
    a, b, A, B, e, f, g, i, _ = _limits(use_p)
    # Relative SDs of T1 and D vs T0. See KIDNEY.md for the identities.
    x, y = np.array(list(product(A, B))).T
    L = np.sqrt((1 - x * x) / (1 - y * y))
    H = L * y - x

    def extent(v):
        v = list(v)
        return min(v), max(v)

    ar, br, er, fr, gr, ir, lr, hr = np.array(
        list(product(a, b, e, f, g, i, extent(L), extent(H)))
    ).T
    u = lr * br - hr * fr
    den = gr * u - ir * fr
    if min(den) <= 0:
        raise ValueError("Cannot bound the ratios across zero")
    t = extent((ar * gr - ir * er) / den)  # SD(Y1)/SD(Y0)
    s = extent((ar * fr - er * u) / den)  # SD(E)/SD(Y0)
    if t[0] <= 1 or s[0] <= 0:
        raise ValueError("Expected positive spread and higher follow-up SD")
    c = extent((v * v - 1 - w * w) / (2 * w) for v, w in product(t, s))
    if c[1] >= 0 or c[0] <= -1:
        raise ValueError("Unexpected baseline/change correlation interval")
    num = extent(z - x * y for x, y, z in product(a, c, i))
    divisor = extent(sqrt((1 - x * x) * (1 - y * y)) for x, y in product(a, c))
    partial = extent(r / d for r, d in product(num, divisor))
    if not -1 < partial[0] <= partial[1] < 0:
        raise ValueError("Unexpected partial correlation interval")
    gain = extent(100 * (1 - sqrt(1 - r * r)) for r in partial)

    def outward(v):
        return [floor(v[0] * 1e6) / 1e6, ceil(v[1] * 1e6) / 1e6]

    return {"partial_r": outward(partial), "rmse_gain_pct": outward(gain)}


def _pvalue(r, df):
    return 2 * student.sf(abs(r) * np.sqrt(df / (1 - r * r)), df)


def _partial(a, b, c):
    return (a - b * c) / np.sqrt((1 - b * b) * (1 - c * c))


def witnesses():
    """Two compatible covariance matrices ordered T0, T1, Y0, Y1, age."""
    # A feasible point in the rounded summary constraints, not observed records.
    V = np.array(
        [
            [0.411130982286, 0.352979738608, -0.018590073250, -0.043052609037],
            [0.352979738608, 0.328405513803, -0.013701917264, -0.036737765949],
            [-0.018590073250, -0.013701917264, 0.017457172935, 0.013061664256],
            [-0.043052609037, -0.036737765949, 0.013061664256, 0.021970544181],
        ]
    )
    J = np.vstack([np.eye(4), [-1, 1, 0, 0], [0, 0, -1, 1]])
    M = J @ V @ J.T
    sd = np.sqrt(np.diag(M))
    r = M / np.outer(sd, sd)
    raw = r[[0, 1, 4, 4, 4, 4, 4, 5, 5], [2, 3, 0, 1, 2, 3, 5, 0, 1]]
    if (
        np.max(abs(raw - R)) >= 0.0005
        or np.max(abs(_pvalue(raw, 78) - P)) >= 0.0005
        or np.max(abs(sd[:4] - [0.64, 0.57, 0.13, 0.15])) >= 0.005
    ):
        raise ValueError("Incompatible marginal moments")

    # Select age correlations inside the printed ranges in Results, Fig. 2.
    q0, q1 = -0.571499, -0.5901520452
    qd = (sd[1] * q1 - sd[0] * q0) / sd[4]
    adj = _partial(r[4, :2], qd, np.array([q0, q1]))
    if (
        np.max(abs(adj - [-0.502, -0.179])) >= 0.0005
        or np.max(abs(_pvalue(adj, 77) - [0.000, 0.114])) >= 0.0005
    ):
        raise ValueError("Incompatible age adjustment in Table 3")

    # Match the Discussion p=.119 for D vs Y1 after age adjustment.
    later = brentq(
        lambda x: _pvalue(_partial(r[4, 3], qd, x), 77) - 0.119, 0, qd / r[4, 3]
    )

    def complete(initial):
        z = sd[:4] * [q0, q1, initial, later] * 13
        W = np.block([[V, z[:, None]], [z[None, :], np.array([[169.0]])]])
        np.linalg.cholesky(W)
        return W

    def residual(initial):
        # Zero the partial covariance between T0 and E given Y0 and age.
        qe = (sd[3] * later - sd[2] * initial) / sd[5]
        a, c = r[0, 2], r[2, 5]
        return (r[0, 5] - a * c) * (1 - initial**2) - (q0 - a * initial) * (
            qe - c * initial
        )

    return complete(brentq(residual, -0.1, 0.2)), complete(0.45)


def _gain(v, controls):
    def variance(idx):
        z = v[idx, 3]
        return v[3, 3] - z @ np.linalg.solve(v[np.ix_(idx, idx)], z)

    return round(
        float(100 * (1 - sqrt(variance(controls + [0]) / variance(controls)))), 6
    )


def analyze():
    """In-sample linear fits and two examples compatible with the aggregates."""
    pair = witnesses()
    return {
        "n": N,
        "r_only": _bounds(False),
        "r_and_p": _bounds(True),
        "baseline_only_example_gain_pct": _gain(pair[0], [2]),
        "age_and_baseline_examples": [
            {
                "age_baseline_r": round(float(v[2, 4] / sqrt(v[2, 2] * v[4, 4])), 6),
                "rmse_gain_pct": _gain(v, [2, 4]),
            }
            for v in pair
        ],
    }
