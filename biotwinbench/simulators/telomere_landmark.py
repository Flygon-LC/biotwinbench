"""Longitudinal forecasts and bounds when only the visit margins are public."""

from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_array

DRIFT = -0.062
# Affine weights for baseline, year one, and offset at year two.
MODELS = {
    "repeat": (0, 1, 0),
    "start": (1, 0, 0),
    "continue": (-1, 2, 0),
    "stable": (0.5, 0.5, 0),
    "linked": (0.5, 0.5, 1.5 * DRIFT),
    "treated": (0, 1, DRIFT),
    "untreated": (0, 1, -0.076),
    "us_difference": (0, 1, 0.026),
}


def forecast(x, y, name):
    a, b, c = MODELS[name]
    return a * x + b * y + c


def unlinked(y, z, n):
    """Exact endpoints over subsets, using the rearrangement of the visit sums."""
    y, z = map(np.sort, (y, z))
    if n < 1 or n > min(len(y), len(z)):
        raise ValueError("overlap")
    return np.array([z[:n].mean() - y[-n:].mean(), z[-n:].mean() - y[:n].mean()])


class VisitBounds:
    """Bound a statistic over all possible histories, returning no assignments."""

    def __init__(self, x, y, z, n, required=None, tolerance=0.0, margin=0.0):
        x, y, z = [np.asarray(a, float) for a in (x, y, z)]
        if (
            not all(a.ndim == 1 and np.isfinite(a).all() for a in (x, y, z))
            or not np.isfinite([tolerance, margin]).all()
            or min(tolerance, margin) < 0
        ):
            raise ValueError("nonfinite or invalid visit")
        if not max(1, len(y) + len(z) - len(x)) <= n <= min(len(y), len(z)):
            raise ValueError("infeasible overlap")
        i, j, k = np.array(
            list(product(range(len(x)), range(-1, len(y)), range(-1, len(z))))
        ).T
        if required is not None:
            # Duplicate ambiguous options under rounding. A positive label must
            # be possible at least somewhere in a dot's reading interval.
            d = y[j] - x[i] + margin
            early = d + 2 * tolerance >= 0 if margin else d + 2 * tolerance > 0
            late = z[k] - x[i] + 2 * margin + 2 * tolerance
            ok = (k < 0) | (late >= 0 if margin else late > 0)
            forced = (d - 2 * tolerance >= 0 if margin else d - 2 * tolerance > 0) & (
                j >= 0
            )
            possible = early & (j >= 0)
            extra = ok & possible & ~forced
            flag = np.r_[forced[ok], np.ones(extra.sum(), bool)]
            i, j, k = [np.r_[a[ok], a[extra]] for a in (i, j, k)]
        complete = (j >= 0) & (k >= 0)
        self.x, self.y, self.z = x[i], y[j], z[k]
        self.complete = complete
        self.n = n
        self.tol = tolerance
        rows = [
            *(i == r for r in range(len(x))),
            *(j == r for r in range(len(y))),
            *(k == r for r in range(len(z))),
            complete,
        ]
        rhs = [1] * (len(rows) - 1) + [n]
        if required is not None:
            rows.append(flag)
            rhs.append(required)
        self.a = csc_array(np.array(rows, dtype=float))
        self.rhs = np.asarray(rhs)

    def endpoint(self, cost, sign):
        c = np.where(self.complete, sign * cost, 0.0)
        sol = milp(
            c,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(self.a, self.rhs, self.rhs),
            options={"mip_rel_gap": 1e-10, "time_limit": 35},
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        chosen = np.rint(sol.x)
        if (
            not np.array_equal(self.a @ chosen, self.rhs)
            or abs(chosen @ c - sol.mip_dual_bound) > 1e-6
        ):
            raise ArithmeticError("assignment certificate failed")
        return sign * (chosen @ c)

    def limits(self, low, high=None):
        if high is None:
            high = low
        return np.array([self.endpoint(low, 1), self.endpoint(high, -1)])

    def mean(self):
        d = self.z - self.y
        return self.limits(d - 2 * self.tol, d + 2 * self.tol) / self.n

    def drops(self, threshold=0.0):
        return self.limits(
            self.y - self.z - 2 * self.tol > threshold,
            self.y - self.z + 2 * self.tol > threshold,
        )

    def difference(self, model, reference):
        """MSE model minus comparator. Expand as product, bound each factor."""
        a, b = [np.array(MODELS[k]) for k in (model, reference)]
        if a[0] == b[0] == 0:
            return np.sort((a[2] - b[2]) * (a[2] + b[2] - 2 * self.mean()))
        x, y, z = self.x, self.y, self.z
        l, r = forecast(x, y, model), forecast(x, y, reference)
        if not self.tol:
            return self.limits((l - z) ** 2 - (r - z) ** 2) / self.n
        ds = self.tol * np.abs(a[:2] - b[:2]).sum()
        ss = self.tol * (np.abs(a[:2] + b[:2]).sum() + 2)
        cases = np.array(
            [
                (l - r + s * ds) * (l + r - 2 * z + t * ss)
                for s, t in product([-1, 1], repeat=2)
            ]
        )
        return self.limits(cases.min(0), cases.max(0)) / self.n
