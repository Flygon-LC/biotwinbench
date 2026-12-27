"""Decompose changes without asserting the instruments are commensurate."""

import itertools
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_redistribution import truncate_change

from . import sources

PLAN = "537c0b5b3d3ab207bd7d6b9b94d50110368f23c9a32da6c3723df4e7089cadf4"


def area(x, y, start=0.0, stop=20.0):
    xp = np.r_[start, x[(x > start) & (x < stop)], stop]
    yp = np.interp(xp, x, y, left=0, right=0)
    return float(1000 * np.sum(np.diff(xp) * (yp[:-1] + yp[1:]) * 0.5))


def score(y, obs, z):
    return {
        "mse_pp2": float(np.mean(((y - obs) * 100) ** 2)),
        "area_bp": area(z, y, z[0], z[-1]),
    }


def run(inputs, folder):
    if sha256((sources.HERE / "WINDOW.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    image, (x, y, _, _), _ = inputs
    u, v = sources.technical(folder, trace=True)
    axis, w, _ = sources.density(image)
    z = np.arange(20, 121) / 10
    a = np.interp(z, x, y, left=0, right=0)
    b = np.interp(z, u, v, left=0, right=0)
    factor = (a @ b) / (a @ a)
    cuts = [0, 2, 3, 5, 8, 20]
    out = {
        "plan": PLAN,
        "boundaries": cuts,
        "bands_bp": {},
        "windows": {},
        "curves": {},
        "best_factor": float(factor),
        "overlap": {
            "same": score(a, b, z),
            "fitted": score(a * factor, b, z),
            "none": score(np.zeros_like(b), b, z),
            "target": score(b, b, z),
        },
    }
    for label, tx, ty in [("tesla", x, y), ("trf", u, v)]:
        out["bands_bp"][label] = [
            area(tx, ty, left, right) for left, right in itertools.pairwise(cuts)
        ]
    positive = np.maximum(v, 0)
    out["above_3"] = area(u, positive, 3) / area(u, positive)
    for c in [1.5, 2, 2.3, 2.5, 3]:
        out["windows"][str(c)] = [area(x, y, c), area(u, v, c)]
        records = []
        for curve in w:

            def estimate(remove, curve=curve, c=c):
                s = np.interp(z, axis, 1 - curve.cumsum())
                s0 = np.interp(c, axis, 1 - curve.cumsum())
                d0 = np.interp(c, x, y)
                d = truncate_change(a, s, d0, s0, remove)
                d[z < c] = 0
                return score(d, b, z)

            records.append({"discard": estimate(1.0), "half": estimate(0.5)})
        out["curves"][str(c)] = records
    return out
