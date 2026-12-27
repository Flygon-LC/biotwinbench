"""Rounding, measurement error and a check on mixing two adjustment conventions."""

import argparse
import json
from dataclasses import dataclass
from math import inf, nextafter, sqrt
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_serial import (
    loss,
    reconstruct,
    scales,
    step_matrix,
)
from studies.telomere.inheritance.evaluate import clean
from studies.telomere.tissues.lymphocytes import CHANGE, matrix

from .evaluate import GROUPS, witness
from .sources import HERE, load


@dataclass(frozen=True)
class Range:
    lo: float
    hi: float

    @staticmethod
    def expand(lo, hi):
        return Range(nextafter(lo, -inf), nextafter(hi, inf))

    def __add__(self, other):
        b = interval(other)
        return Range.expand(self.lo + b.lo, self.hi + b.hi)

    __radd__ = __add__

    def __neg__(self):
        return Range(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-interval(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        b = interval(other)
        vals = [x * y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Range.expand(min(vals), max(vals))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = interval(other)
        if b.lo <= 0:
            raise ValueError("Need positive denominator")
        return self * Range.expand(1 / b.hi, 1 / b.lo)

    def __rtruediv__(self, other):
        return interval(other) / self

    def root(self):
        return Range.expand(sqrt(self.lo), sqrt(self.hi))

    def show(self):
        return [
            int(np.floor(self.lo * 1000)) / 1000,
            int(np.ceil(self.hi * 1000)) / 1000,
        ]


def interval(v, delta=0):
    if isinstance(v, Range):
        return v
    return Range.expand(float(v) - delta, float(v) + delta)


def rounding(tables, rho, mult=1.0):
    R, Q, S, x, y = tables
    a = [interval(v, 0.005 * mult) for v in x]
    b = [interval(v, 0.005 * mult) for v in y]
    q = [((1 - v * v) / (1 - u * u)).root() for u, v in zip(a, b)]
    k = [1 / (v - u * r) for u, v, r in zip(a, b, q)]
    d = [r * s for r, s in zip(q, k)]
    indices = range(4)
    base = sum(k[i] * k[i] * (1 - b[i] * b[i]) for i in indices)

    def get(z, i, j):
        if i == j:
            return interval(1)
        return interval(z[i, j], (0.005 if z is S else 0.0005) * mult)

    def reduction(ids):
        w = interval(rho) / (len(ids) - 1)
        total = interval(0.0)
        for i in ids:
            for j in ids:
                if i == j:
                    continue
                twice = (
                    k[i] * k[j] * get(Q, i, j)
                    - get(R, i, j)
                    - d[i] * d[j] * get(S, i, j)
                )
                total += w * (twice - 2 * get(R, i, j) * a[i] * d[i])
                for h in ids:
                    if h != i:
                        total -= w * w * (get(R, j, h) - get(R, i, j) * get(R, i, h))
        return total

    t, all_cells = [reduction(GROUPS[g]) for g in ("T", "all")]
    return {
        "T_own": (100 * t / base).show(),
        "all_own": (100 * all_cells / base).show(),
        "T_all": (100 * (t - all_cells) / (base - all_cells)).show(),
    }


def decompose(m, rho, noise):
    # Independent baseline error with variance noise occurs with opposite signs in X and D.
    R, D, Z = m
    I = noise * np.eye(4)
    block = witness(m, 0.16) - np.block([[I, -I], [-I, I]])
    floor = np.linalg.eigvalsh(block)[0]
    if floor <= 0:
        raise ValueError("Infeasible noise assumption")
    true = R - I, D - I, Z + I
    own = np.diag(np.diag(true[2]) / (1 - noise))
    base = loss(true, own)
    out = {"variance": noise, "joint_floor": floor}
    for name in ("T", "all"):
        off = step_matrix(4, GROUPS[name], rho)
        A = own + off - np.diag(np.diag(off @ true[0]) / (1 - noise))
        out[name] = 100 * (1 - loss(true, A) / base)
    return out


def noise_null(m, rho):
    # Independent change and independent baseline measurement error.
    # Match the observed baseline and change marginals. Cross-time tables will differ.
    R, D, _ = m
    v = 0.15
    I = v * np.eye(len(R))
    if min(np.linalg.eigvalsh(x - I)[0] for x in (R, D)) <= 0:
        raise ValueError("Noise null impossible")
    own = -I
    null = R, D, -I
    out = {"variance": v}
    for key in ("T", "all"):
        A = step_matrix(4, GROUPS[key], rho, start=R, change_cov=-np.diag(I))
        out[key] = 100 * (1 - loss(null, A) / loss(null, own))
    return out


def equal_direction_audit(tables):
    # Additional hypothesis only. S4 adjusted change beta and Table 4 are not inputs to the main results.
    R, _, _, a, b = tables
    _, D, Z = reconstruct(*tables)
    _, d = scales(a, b)
    r = np.array([0.1, 0.01, -0.08, -0.06])
    c = d * (r * np.sqrt((1 - a * a) / (1 - r * r)) - a)
    sd = np.sqrt(d * d + 2 * c * a * d + c * c)
    need = matrix(CHANGE, 4) * np.outer(sd, sd) - D - R * np.outer(c, c)
    i, j = 0, 2
    value = (need[i, j] - 2 * c[j] * Z[i, j]) / (c[i] - c[j])
    return {
        "implied_cov_change_B_start_positive": 2 * Z[i, j] - value,
        "max_absolute": d[i],
    }


def study(directory):
    rho = json.loads((HERE.parent / "tissues/internal.json").read_text())["main"]["rho"]
    tables = load(directory)
    m = reconstruct(*tables)
    return {
        "rounding": rounding(tables, rho),
        "double": rounding(tables, rho, 2),
        "remove_noise": [decompose(m, rho, n) for n in [0, 0.03, 0.06, 0.09, 0.12]],
        "only_noise": noise_null(m, rho),
        "posthoc_adjustment": equal_direction_audit(tables),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    output = json.dumps(clean(study(opts.directory)), indent=2, allow_nan=False) + "\n"
    dest = HERE / "sensitivity.json"
    if opts.check:
        if output != dest.read_text():
            raise SystemExit("Sensitivity changed")
        print("Serial sensitivity matched.")
    else:
        dest.write_text(output)
