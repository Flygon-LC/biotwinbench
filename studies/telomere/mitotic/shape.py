"""Bound how well a decelerating common law could ever fit these visits."""

import json
import math
import sys
from fractions import Fraction as Q
from hashlib import sha256

import numpy as np
from scipy.optimize import nnls

from .bound import rational_weights
from .evaluate import HERE, m, panel, sources

PLAN = "950e830a754300100e676e0859a122b104b34c782bf69a0975fe032594744470"


def envelope(ds):
    x = ds.design[:, 3]
    starts = ds.design[:, 2]
    y = ds.actual[:, 0]
    w = rational_weights(ds)
    qx, qy = [[Q(float(v)) for v in vec] for vec in (x, y)]
    if min(qx) < 0:
        raise ValueError("Negative extrapolation")
    # Positive x only. Ratio(i) <= ratio(j) whenever both x and initial D are larger.
    pairs = (
        (x[:, None] >= x[None, :])
        & (starts[:, None] >= starts[None, :])
        & (x[None, :] > 0)
    )
    i, j = np.where(pairs & (y[:, None] * x[None, :] > y[None, :] * x[:, None]))
    scale = np.sqrt(ds.weights)
    matrix = np.zeros((len(x), len(i)))
    indices = np.arange(len(i))
    matrix[i, indices] = x[j] / scale[i]
    matrix[j, indices] = -x[i] / scale[j]
    dual = nnls(matrix, y * scale, maxiter=100 * len(y))[0] if len(i) else []
    flow = [Q(0)] * len(x)
    for k in np.flatnonzero(dual):
        a, b = i[k], j[k]
        amount = Q(float(dual[k]))
        if not (amount >= 0 and qx[a] >= qx[b] > 0 and starts[a] >= starts[b]):
            raise ValueError("Invalid certificate")
        flow[a] += amount * qx[b]
        flow[b] -= amount * qx[a]

    def minimum(use_flow, cap):
        # Minimize weighted error plus the inequality penalties separately in each row.
        lower = Q(0)
        for wt, t, z, delta in zip(w, qy, qx, flow, strict=True):
            d = delta if use_flow else 0
            unconstrained = t - d / wt
            fitted = (min(z, unconstrained) if cap else unconstrained) if z else 0
            lower += wt * (fitted - t) ** 2 + 2 * d * fitted
        return max(0.0, math.nextafter(float(lower), -math.inf))

    fit = m.local(ds, 0)
    actual = sum(
        wt * (Q(float(t)) - v) ** 2 for wt, t, v in zip(w, fit, qy, strict=True)
    )
    return {
        "local": math.nextafter(float(actual), math.inf),
        "retained": minimum(True, False),
        "slower": minimum(False, True),
        "joint": minimum(True, True),
        "inequalities": int(np.count_nonzero(dual)),
        "zero_speed": int((x == 0).sum()),
    }


def build(folder):
    if sha256((HERE / "SHAPE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    (src, dst, _, _), _ = sources.joined(sources.cache(folder))
    a, d = map(m.History.make, (src, dst))
    rate = min(0, m.slope(a.actual[:, 0], a.actual[:, 1], a.weights))
    envelope_all = envelope(d)
    omit = [envelope(tr) for tr, _ in d.split()]
    ratios = [v["joint"] / v["local"] for v in omit]
    cap, pro = m.refit_growth(d)
    local = m.local(d, 0)
    out = {
        "plan": PLAN,
        "floor": envelope_all,
        "omit_joint_local": [min(ratios), max(ratios), sum(t > 1 for t in ratios)],
    }
    for j, k in enumerate(["growth", "methylation"]):
        r = rate if j else 1.0
        p = {
            "original": r * d.saturation,
            "adjusted": m.adjusted(d, j, rate),
            "fit_ceiling": r * cap,
            "fit_scale": r * pro,
            "local": m.local(d, j),
        }
        if j:
            p["local_growth"] = r * local
        sq, ms = panel(d, j, p)
        out[k] = ms
        for name, v in ms.items():
            v["better_than_local"] = int((sq[name] < sq["local"]).sum())
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
