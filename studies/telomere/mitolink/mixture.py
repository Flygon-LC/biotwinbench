"""Exact two-source mixture and an explicit bound for perturbed future labels."""

import json
import sys
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import batch, oja, rate, shift, sources
from .evaluate import HERE

PLAN = "3ac269b6b40df9cc151d5edaba5ab2f6cda314993a61d3c487e5e2e3c5995f15"


def minimum(q):
    a, b, c = q
    v = np.clip(-b / (2 * a), 0, 1) if a > 0 else float(a + b < 0)
    return {"sturm_weight": v, "mse": v * (a * v + b) + c}


def poly(z, w):
    e = z[0]
    d = z[1] - e
    return np.array([w @ (d * d), 2 * w @ (e * d), w @ (e * e)])


def evaluate(fits, b, delta):
    t, v, _, _, g, _, y, *_ = b.x.T
    h, l = [
        np.stack([c.forecast(t, g, y, v, shift.scale(b)) for c in pair])
        for pair in fits
    ]
    base = poly(h - b.y, b.w)
    model = poly(l - b.y, b.w)
    gap = model - base
    worst_gap = max(abs(l - h) @ b.w)
    return {
        "history": minimum(base),
        "scaled": minimum(model),
        "difference": gap.tolist(),
        "minimum": minimum(gap),
        "label_bound": minimum(gap)["mse"] - 2 * delta * worst_gap,
    }


def jitter(rows, rng):
    ans = []
    for k, r in rows:
        v = r.copy()
        dt, dg, dy = rng.uniform(-2, 2, size=(3, len(v)))
        v[:, 0] += dt * oja.DAY_PIXEL
        v[:, 1] += dg * oja.figure.X_UNIT
        v[:, 2] = np.log(np.exp(v[:, 2]) + dy * oja.figure.Y_UNIT)
        ans.append((k, v))
    return ans


def build(folder):
    if sha256((HERE / "MIXTURE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Mixture plan mismatch")
    root = sources.cache(folder)
    labs = [rate.fixed(sources.salpea(root)[0]), rate.fixed(sources.sturm(root))]
    fits = [
        [m.EarlyTransition.fit(a, include) for a in labs] for include in (False, True)
    ]
    rows = oja.traces(root)
    b = rate.fixed(rows)
    delta = -np.log1p(
        -2
        * oja.figure.Y_UNIT
        / np.min(np.concatenate([np.exp(r[2:, 2]) for _, r in rows]))
    )
    for i, a in enumerate(labs):
        forecast = batch.forecasts(a, b)
        for j, name in enumerate(("history", "scaled")):
            pred = fits[j][i].forecast(
                b.x[:, 0], b.x[:, 4], b.x[:, 6], b.x[:, 1], shift.scale(b)
            )
            np.testing.assert_allclose(pred, forecast[name], rtol=1e-10, atol=1e-12)
    result = evaluate(fits, b, delta)
    omitted = [evaluate(fits, tr, delta) for tr, _ in b.split()]
    rng = np.random.default_rng(6617)
    v = [
        evaluate(fits, rate.fixed(jitter(rows, rng)), 0)["minimum"]["mse"]
        for _ in range(500)
    ]
    return {
        "plan": PLAN,
        "delta": delta,
        "all": result,
        "omissions": len(omitted),
        "worst_omission": min(x["minimum"]["mse"] for x in omitted),
        "omitted_label_bound": min(x["label_bound"] for x in omitted),
        "jitter": {
            "n": len(v),
            "positive": int(np.sum(np.array(v) > 0)),
            "lowest": min(v),
            "highest": max(v),
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
