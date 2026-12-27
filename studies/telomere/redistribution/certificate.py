"""Exact optimality checks for the raw empirical changes. Never export row values."""

import math
from fractions import Fraction as Q
from hashlib import sha256
from itertools import permutations, product
from xml.etree import ElementTree

import numpy as np

from . import calibration, sources

PLAN = "c06e98a5391bfd0f7055807be19a672dbc9295e6c1e2ee054773680978b5811c"


def dot(a, b):
    return sum((i * j for i, j in zip(a, b, strict=True)), Q(0))


def basis(cols, y):
    """Solve the full-rank active normal equations exactly."""
    mat = [[dot(a, b) for b in cols] + [dot(a, y)] for a in cols]
    for i in range(len(mat)):
        pivot = mat[i][i]
        row = [x / pivot for x in mat[i]]
        for j, r in enumerate(mat):
            if j != i:
                mat[j] = [x - r[i] * v for x, v in zip(r, row, strict=True)]
        mat[i] = row
    return [r[-1] for r in mat]


def exact(x, loss, offset=False):
    from scipy.optimize import nnls

    def center(col):
        mu = sum(col, Q(0)) / len(col) if offset else Q(0)
        return [z - mu for z in col]

    y = center(loss)
    cols = [center([Q(int(q)) for q in v]) for v in calibration.increments(x).T]
    w, _ = nnls(np.array(cols, float).T.copy(), np.array(y, float), maxiter=5000)
    active = [z for z, u in zip(cols, w, strict=True) if u > 1e-10]
    weights = basis(active, y)
    r = [v - dot([z[j] for z in active], weights) for j, v in enumerate(y)]
    if (
        any(u < 0 for u in weights)
        or any(dot(a, r) > 0 for a in cols)
        or dot(r, r) != dot(y, r)
    ):
        raise ArithmeticError("Invalid rational certificate")
    return dot(r, r), dot(y, y)


def refinements(x):
    v = x.ravel()
    groups = [np.flatnonzero(v == a) for a in np.unique(v)]
    for order in product(*(permutations(k) for k in groups)):
        yield np.argsort(np.concatenate(order)).reshape(x.shape)


def audit(x, y, step, offset=False):
    loss = [Q(str(a)) - Q(str(b)) for a, b in y]
    num, den = exact(x, loss, offset)
    # NNLS proposes faces only. Every refined ordering has to pass exact checks.
    alternatives = [exact(v, loss, offset)[0] for v in refinements(x)]
    residual = math.sqrt(float(min(alternatives)))
    norm = math.sqrt(float(den))
    radius = step * math.sqrt(len(y))
    return {
        "ratio": str(num / den),
        "refinements": len(alternatives),
        "minimum_after_ties": float(min(alternatives) / den),
        "rounding_floor": (max(0.0, residual - radius) / (norm + radius)) ** 2,
        "mean_only_fraction": float((den - sum(loss) ** 2 / len(y)) / den)
        if not offset
        else 1.0,
    }


def lower(n, m, k, mean, sd, population=False):
    """At least k of m pairs have an incompatible direction out of n readings."""
    if not 0 < k <= m <= n:
        raise ValueError("Inconsistent counts")
    sq = (n if population else n - 1) * sd**2
    total = max(0.0, k * mean - math.sqrt(sq * k * (n - k) / n))
    sse = total**2 / k
    return {"rmse_bp": math.sqrt(sse / m) * 1000, "fraction": sse / (n * mean**2 + sq)}


def run(folder):
    if sha256((sources.HERE / "CERTIFICATE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    obs = sources.pairs(folder)
    out = {"plan": PLAN}
    for key, i, step in [("to_blot", 1, 0.01), ("to_qpcr", 0, 0.0001)]:
        out[key] = {
            k: audit(obs[:, :, 1 - i], obs[:, :, i], step, b)
            for k, b in [("static", False), ("offset", True)]
        }
    body = " ".join(
        "".join(
            ElementTree.parse(folder / "9574912.xml").find(".//body").itertext()
        ).split()
    )
    if any(
        t not in body
        for t in (
            "0.52 ± 0.34 kb",
            "0.47 ± 0.34 kb",
            "42/73 recipients",
            "shorter in all recipients",
            "73 out of the 75 donor-recipient pairs",
        )
    ):
        raise ValueError("Check summary")
    out["hct"] = {
        name: {
            "nominal": lower(75, 73, 31, v, 0.34),
            "wide": lower(75, 73, 31, v - 0.005, 0.345, True),
        }
        for name, v in [("blot", 0.52), ("tesla", 0.47)]
    }
    return out
