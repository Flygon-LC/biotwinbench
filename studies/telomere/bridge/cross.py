"""Reverse the same people in training and testing across 21 averaged fits."""

from hashlib import sha256

import numpy as np

from . import pool
from .pool import HERE, panel, read

PLAN = "b9fc6e027978d79b7f44e5a9a60619ebc79a4bb37cc18a8a1c52096c24765d38"


def table(a, b, z):
    rows = {k: [] for k in pool.BASE}
    for i in range(a.size + 1):
        pred, _ = pool.ensemble(a, b, z, i)
        parts = pool.errors(b, pred)

        def totals(k, parts=parts):
            c = parts[k]
            return c.sum() - np.r_[c, 0.0]

        for k, v in pool.BASE.items():
            rows[k].append(100 * (1 - totals(k) / totals(v)))
    return {k: np.stack(x) for k, x in rows.items()}


def report(x, y):
    u, v = np.broadcast_arrays(x, y)
    t = (u + v) / 2
    return {
        "count": t.size,
        "minimum": float(t.min()),
        "maximum": float(t.max()),
        "negative": int((t < 0).sum()),
        "both_negative": int(((u < 0) & (v < 0)).sum()),
        "negative_by_country": [int((d < 0).sum()) for d in (u, v)],
    }


def describe(x, y):
    def singles(a, b):
        return report(np.r_[a[:-1, -1], a[-1, :-1]], np.r_[b[:-1, -1], b[-1, :-1]])

    xt, yt = np.broadcast_arrays(x[-1:, :], y[:, -1:])

    def pairs(a, b):
        return report(a[:-1, :-1], b[:-1, :-1])

    return {
        "original": [float(x[-1, -1]), float(y[-1, -1])],
        "one_test": singles(xt, yt),
        "one_both": singles(x, y),
        "pair_test": pairs(xt, yt),
        "pair_both": pairs(x, y),
    }


def build(folder, download=False):
    if sha256((HERE / "CROSS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed sensitivity plan")
    keys, z, people = read(folder, download)
    a, b = [panel(r, keys) for r in people]
    u, v = table(a, b, z), table(b, a, z)
    out = {k: describe(u[k], v[k].T) for k in pool.BASE}
    out["plan"] = PLAN
    j = int(u["identity"][-1, :-1].argmin())
    for k in pool.BASE:
        out[k]["check_omission"] = [float(u[k][-1, j]), float(v[k][j, -1])]
    return out
