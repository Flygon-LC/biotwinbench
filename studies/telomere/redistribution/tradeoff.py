"""Finite-sample certificate linking level accuracy to changes under one calibration."""

import math
from fractions import Fraction as Q
from hashlib import sha256

import numpy as np

from . import certificate, sources

PLAN = "ec73df9566d5bc06fc72c3823a5cec4fa93f1325066bf157d544817cad58df68"
WEIGHTS = (Q(1, 100), Q(1, 10), Q(1), Q(10), Q(100))
LIMITS = (100, 110, 125, 150, 200)


def center(v):
    mu = sum(v) / len(v)
    return [x - mu for x in v]


def delta(v):
    return [v[i] - v[i + 1] for i in range(0, len(v), 2)]


def gram(cols, y):
    inner = certificate.dot
    return (
        [[inner(a, b) for b in cols] for a in cols],
        [inner(a, y) for a in cols],
        inner(y, y),
    )


def certificate_set(order, y):
    """Return the optimal penalized SSE. Check full KKT conditions exactly."""
    from scipy.optimize import nnls

    levels = order.ravel()
    cols = [center([Q(int(x > z)) for x in levels]) for z in np.unique(levels)[:-1]]
    differences = [delta(v) for v in cols]
    u = center(y)
    v = delta(y)
    h, j, k = gram(cols, u)
    a, b, c = gram(differences, v)
    pairs = [(Q(0), certificate.exact(order, v)[0])]
    for weight in WEIGHTS:
        scale = math.sqrt(weight)
        mat = np.vstack(
            [np.array(differences, float).T, scale * np.array(cols, float).T]
        )
        weights, _ = nnls(
            mat, np.r_[np.asarray(v, float), scale * np.asarray(u, float)], maxiter=5000
        )
        active = [i for i, x in enumerate(weights) if x > 1e-10]

        def system(i, weight=weight, active=active):
            return [a[i][l] + weight * h[i][l] for l in active] + [b[i] + weight * j[i]]

        rows = [system(i) for i in active]
        for i in range(len(rows)):
            r = [z / rows[i][i] for z in rows[i]]
            for l, s in enumerate(rows):
                if i != l:
                    rows[l] = [p - s[i] * q for p, q in zip(s, r, strict=True)]
            rows[i] = r
        w = [r[-1] for r in rows]
        dual = [
            certificate.dot(system(i)[:-1], w) - system(i)[-1] for i in range(len(cols))
        ]
        if any(z < 0 for z in [*w, *dual]) or any(dual[i] for i in active):
            raise ArithmeticError("Invalid penalized certificate")
        value = c + weight * k - certificate.dot(w, [system(i)[-1] for i in active])
        pairs.append((weight, value))
    return pairs


def analyze(x, target, ties=False):
    y = [Q(str(v)) for v in target.ravel()]
    q = center([Q(str(v)) for v in x.ravel()])
    r = center(y)
    d = center(delta(y))
    dot = certificate.dot
    line = dot(r, r) - dot(q, r) ** 2 / dot(q, q)
    constant = dot(d, d)
    cert = certificate_set(x, y)

    def ratios(certs):
        return {
            str(p): max(obj - w * line * p / 100 for w, obj in certs) / constant
            for p in LIMITS
        }

    bounds = ratios(cert)
    result = {
        "vs_constant": {k: float(v) for k, v in bounds.items()},
        "exact_bound": str(bounds["100"]),
        "level_sse": str(line),
        "constant_sse": str(constant),
        "optima": {str(w): str(score) for w, score in cert},
    }
    if ties:
        limits = [
            ratios(c)
            for c in (certificate_set(v, y) for v in certificate.refinements(x))
        ]
        result["ties"] = {k: float(min(d[k] for d in limits)) for k in bounds}
    return result


def run(folder):
    if sha256((sources.HERE / "TRADEOFF.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    obs = sources.pairs(folder)
    out = {"plan": PLAN}
    for k, i in [("to_blot", 1), ("to_qpcr", 0)]:
        x = obs[:, :, 1 - i]
        y = obs[:, :, i]
        item = analyze(x, y, i == 1)
        omit = [
            analyze(x[m], y[m])["vs_constant"]["100"]
            for m in ~np.eye(len(x), dtype=bool)
        ]
        out[k] = {
            **item,
            "omit": [min(omit), max(omit)],
            "above_one": sum(v > 1 for v in omit),
        }
    return out
