"""Compare cross-fitted calibration under one shared source slope."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_clocks import age_terms, groups

from . import sources
from .cells import rescale
from .evaluate import gain, interval


def inputs(p):
    if isinstance(p, sources.Survey):
        return (
            age_terms(p.x),
            np.column_stack([p.x[:, 8:12], p.x[:, 7]]),
            p.strata * 100 + p.unit,
        )
    h = age_terms(p.trend)
    if p.trend[:, 2].max() > 0:
        h = np.column_stack([h, p.trend[:, 2]])
    return h, np.column_stack([p.blood[:, 1:], p.y]), p.group


def calibrate(h, v, w):
    w = w / w.sum(1)[:, None]
    wt = h.T * w[:, None]
    coef = np.linalg.solve(wt @ h, wt @ v)
    error = v - h @ coef
    cov = (error.transpose(0, 2, 1) * w[:, None]) @ error
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    cor = cov / sd[:, :, None] / sd[:, None, :]
    slope = (cor[:, 0, -1] - cor[:, 1, -1]) / (2 - 2 * cor[:, 0, 1])
    beta = np.linalg.solve(cor[:, :4, :4] + 0.01 * np.eye(4), cor[:, :4, 4:])
    return coef, sd, slope, beta


def forecasts(h, v, w, fold, imported):
    estimates = {name: np.empty_like(w) for name in ("age", "imported", "local", "all")}
    for i in range(5):
        train = fold != i
        coef, sd, local, beta = calibrate(h[train], v[train], w[:, train])
        base = h[~train] @ coef
        clocks = (v[~train, :4] - base[:, :, :4]) / sd[:, None, :4]
        score = (clocks[:, :, 0] - clocks[:, :, 1]) * sd[:, 4:]
        b = base[:, :, -1]
        for k, a in [
            ("age", b),
            ("imported", b + score * imported[:, None]),
            ("local", b + score * local[:, None]),
            ("all", b + (clocks @ beta)[:, :, 0] * sd[:, 4:]),
        ]:
            estimates[k][:, ~train] = a
    return estimates


def components(base, forecast, y):
    residual = y - base
    correction = forecast - base
    lin = 200 * (residual @ correction) / (residual @ residual)
    quad = 100 * (correction @ correction) / (residual @ residual)
    return {
        "linear": float(lin),
        "quadratic": float(quad),
        "best_multiplier": float(max(lin, 0) / (2 * quad)),
        "best_possible": float(max(lin, 0) ** 2 / (4 * quad)),
        "break_even": float(max(lin, 0) / quad),
    }


def compare(p, slope, weight):
    z, v, g = inputs(p)
    h = np.column_stack([np.ones(len(v)), z])
    fold = groups(g)
    vals = {"age": [], "local": [], "all": [], "weighted": []}
    y = v[:, 4]
    unit = p.weight if isinstance(p, sources.Survey) else np.ones(len(v))
    for start in range(0, len(slope), 32):
        sl = slice(start, start + 32)
        w = weight[sl]
        pred = forecasts(h, v, w, fold, slope[sl])
        if not start:
            obs = {k: t[0] for k, t in pred.items()}
        a = (pred["imported"] - y) ** 2 * w
        for k, dest in vals.items():
            r = (pred[k if k != "weighted" else "age"] - y) ** 2 * w
            s = unit if k == "weighted" else 1.0
            dest.extend(gain((a * s).sum(1), (r * s).sum(1)))
    point = {k: interval(t[0], t[1:]) for k, t in vals.items()}
    age = z[:, 0] < 0
    male = z[:, 2] == 1
    point["strata"] = {
        k: float(
            gain(
                np.sum((obs["imported"][s] - y[s]) ** 2),
                np.sum((obs["age"][s] - y[s]) ** 2),
            )
        )
        for k, s in [("young", age), ("old", ~age), ("men", male), ("women", ~male)]
    }
    point["n"] = len(v)
    point["curve"] = components(obs["age"], obs["imported"], y)
    point["rmse"] = {k: float(np.mean((y - a) ** 2) ** 0.5) for k, a in obs.items()}
    if not isinstance(p, sources.Survey):
        del point["weighted"]
    return point, np.array(vals["age"])


def run(folder):
    if (
        sha256(Path(__file__).with_name("SHIFT.md").read_bytes()).hexdigest()
        != "78db9a421a9e5684fbeec77fe22b9264feb075a5ca2098374da1742ed23407ec"
    ):
        raise ValueError("plan changed")
    folder = sources.verify(folder)
    a, b = [sources.us(folder, j) for j in (1999, 2001)]
    rng = np.random.default_rng(3231)

    def weights(p):
        if isinstance(p, sources.Survey):
            wt = rescale(p, rng)[:1000]
        else:
            ids, ix = np.unique(p.group, return_inverse=True)
            wt = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=1000)[
                :, ix
            ]
        return np.vstack([np.ones(len(p.y)), wt])

    z, v, _ = inputs(a)
    h = np.column_stack([np.ones(len(v)), z])
    s = np.concatenate([calibrate(h, v, w)[2] for w in np.array_split(weights(a), 32)])
    out = {"slope": interval(s[0], s[1:])}
    out["us"], first = compare(b, s, weights(b))
    for key, p in [
        ("current", sources.sweden(folder, True)),
        ("future", sources.sweden(folder)[1]),
    ]:
        out[key], second = compare(p, s, weights(p))
        if key == "current":
            d = first - second
            out["difference"] = interval(d[0], d[1:])
    return out


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
