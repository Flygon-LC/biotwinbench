"""Marker geometry, sampling uncertainty and sex-stratified tail comparisons."""

import itertools
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_redistribution as model

from . import evaluate, sources

PLAN = "6973e8d22c4dc36fb454bc3a7bfcd031ed43cd9fa49e3f5a0d8167e40cf88055"
CRIT = 2.1447866879169273  # 0.975 quantile t, 14 df


def stats(points):
    mean = points.mean()
    se = points.std(ddof=1) / np.sqrt(len(points))
    return {
        "mean": float(mean),
        "se": float(se),
        "t": float(mean / se) if se else None,
        "interval": [float(mean - CRIT * se), float(mean + CRIT * se)],
    }


def bounds(a, b):
    if a.shape != (15,) or b.shape != (15,):
        raise ValueError("Expected 15 pairs")
    left = np.sort(a)
    right = np.sort(b)
    return {"narrow": stats(left - right), "wide": stats(left - right[::-1])}


def rounded(total, sub):
    u, du, ru = total[:3]
    v, dv, rv = sub[:3]

    def possible(a, b, c, d):
        x = u + a * 0.05
        y = v + b * 0.05
        h = (dv + c * rv) / (du + d * ru)
        return (y - x * h) / (1 - h)

    vals = [possible(*a) for a in itertools.product((-1, 1), repeat=4)]
    return list(map(float, [min(vals), max(vals)]))


def groups(fit, rows):
    data = []
    errors = {}
    for i, x in enumerate(rows):
        mu, delta = x[0, :2]
        tail = x[1:, 0]
        y = x[1:, 1]
        predictions = {
            "shift": np.ones(2),
            **model.response(fit),
            **model.paired_controls(rows[1 - i], mu, tail),
        }
        for limit in [0, 1, 1.5, 2, 2.5, 3]:
            predictions["floor_" + str(limit)] = model.floor_response(mu, tail, limit)
        pred = {}
        for k, v in predictions.items():
            z = v * delta
            errors.setdefault(k, []).extend((1000 * (z - y)) ** 2)
            pred[k] = {
                "loss_kb": z.tolist(),
                "inside": ((z >= x[1:, 3]) & (z <= x[1:, 4])).tolist(),
            }
        data.append(
            {
                "whole": [float(mu), float(delta)],
                "tail_loss_kb": y.tolist(),
                "predictions": pred,
                "rounding_only": [rounded(x[0], v) for v in x[1:]],
            }
        )
    return {
        "women": data[0],
        "men": data[1],
        "rmse_bp": {k: float(np.sqrt(np.mean(v))) for k, v in errors.items()},
    }


def run(inputs, folder):
    if sha256((sources.HERE / "CONTRAST.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    img, (x, y, loss, _), _ = inputs
    a, b, integral = sources.technical(folder)
    se = stats(a)["se"]
    fit = model.Distribution(model.locations(*sources.density(img)[:2]))
    sensitivity = {}
    for key, s in [("low", loss - se), ("high", loss + se)]:
        sensitivity[key] = evaluate.annual(
            fit, [3.97 + s / 2, 3.97 - s / 2], np.interp(evaluate.Z, x, y)
        )
    return {
        "plan": PLAN,
        "tesla": stats(a),
        "trf": stats(b),
        "trf_integral": integral,
        "difference": bounds(a, b),
        "sensitivity": sensitivity,
        "twins": groups(fit, sources.twins(folder)),
    }
