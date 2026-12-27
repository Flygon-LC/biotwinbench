"""Retrospective cross-study comparison of passage and recorded population growth."""

import json
import sys
from hashlib import sha256

import numpy as np

from . import bound, figure, limit
from .evaluate import HERE, HayflickParams, gain, m, sources

PLAN = "b13ddf1baca84c78491b199b5d85e6e59308fd793bc90547916ee35eb0e30849"


def changes(rows, log=True, anchor=0, first=False, pixels=0):
    """Central values and conservative coordinate boxes for the figure reading."""
    result = []
    for i, a in rows:
        if len(a) <= anchor + 1:
            continue
        if first:
            a = a[: anchor + 2]
        p, d, y = a[anchor:].T
        unit = (lambda t: np.log(t)) if log else (lambda t: t)
        center = np.c_[p[1:] - p[0], d[1:] - d[0], unit(y[1:]) - unit(y[0])]
        high, low = y + pixels * figure.Y_UNIT, y - pixels * figure.Y_UNIT
        l = center.copy()
        u = center.copy()
        u[:, 1] += 2 * pixels * figure.X_UNIT
        l[:, 1] -= 2 * pixels * figure.X_UNIT
        l[:, 2] = unit(low[1:]) - unit(high[0])
        u[:, 2] = unit(high[1:]) - unit(low[0])
        result.append((i, center, l, u))
    lengths = [len(a) for _, a, _, _ in result]
    ids = np.repeat([i for i, *_ in result], lengths)
    w = np.repeat(1 / (len(lengths) * np.array(lengths)), lengths)
    return ids, w, *(np.concatenate(c) for c in list(zip(*result, strict=True))[1:])


def mult(a, b):
    return np.array([x * y for x in a for y in b])


def uncertainty(train, test, j):
    _, w, _, l, u = train
    if min(l[:, j]) <= 0:
        raise ValueError("Expected positive growth")
    num = mult([l[:, j], u[:, j]], [l[:, 2], u[:, 2]])
    low = w @ num.min(0)
    high = w @ num.max(0)
    slopes = mult([low, high], [1 / (w @ l[:, j] ** 2), 1 / (w @ u[:, j] ** 2)])
    _, w, _, l, u = test
    pred = mult([l[:, j], u[:, j]], [slopes.min(), slopes.max()])
    lo = pred.min(0) - u[:, 2]
    hi = pred.max(0) - l[:, 2]
    return [
        w @ np.maximum(0, np.maximum(lo, -hi)) ** 2,
        w @ np.maximum(abs(lo), abs(hi)) ** 2,
    ]


def conditional(train, test, us=None):
    lines, w, x, _, _ = train
    ids, q, z, _, _ = test
    all_ids = np.unique(ids)
    n = len(all_ids)
    draws = np.random.default_rng(6504).integers(n, size=(5000, n))

    def errors(p):
        e = p - z[:, 2]
        return np.array(
            [np.average(e[ids == i] ** 2, weights=q[ids == i]) for i in all_ids]
        )

    def fit(j, keep):
        return m.slope(x[keep, j], x[keep, 2], w[keep])

    sq = {"zero": errors(0)}
    if us is not None:
        sq["us"] = errors(us * z[:, 1])
    models = {}
    for name, j in [("passage", 0), ("count", 1)]:
        rate = fit(j, slice(None))
        sq[name] = errors(rate * z[:, j])
        refit = np.zeros(len(z))
        for i in all_ids:
            r = ids != i
            refit[~r] = z[~r, j] * m.slope(z[r, j], z[r, 2], q[r])
        sq[name + "_local"] = errors(refit)
        models[name] = {"source_rate": rate, "pixel_mse": uncertainty(train, test, j)}
        if us is not None:
            counts = np.bincount(ids)
            weights = [limit.Q(1, n * int(counts[i])) for i in ids]
            y = limit.values(z[:, 2])
            models[name]["affine"] = float(
                limit.floor(y, [limit.values(z[:, j])], weights, True)
            )
            models[name]["nonincreasing"] = bound.optimal(z[:, [j]], -z[:, 2], weights)[
                "lower"
            ]
    a, b = sq["passage"], sq["count"]
    omit_train = [
        gain(*(errors(fit(j, lines != i) * z[:, j]).mean() for j in (0, 1)))
        for i in np.unique(lines)
    ]
    omit_test = gain(a.sum() - a, b.sum() - b)
    return {
        "lines": n,
        "targets": len(z),
        "models": models,
        "mse": {k: r.mean() for k, r in sq.items()},
        "count_gain": gain(a.mean(), b.mean()),
        "wins": int((b < a).sum()),
        "interval": np.percentile(
            gain(a[draws].mean(1), b[draws].mean(1)), [2.5, 97.5]
        ).tolist(),
        "omit_train": [min(omit_train), max(omit_train)],
        "omit_test": [min(omit_test), max(omit_test)],
    }


def passages(rows):
    # No per-day clipping. The forecast time is measured in passages.
    ids, w, z, _, _ = changes(rows, True, 1)
    items = []
    for _, a in rows:
        if len(a) < 3:
            continue
        v = (a[1, 1] - a[0, 1]) / (a[1, 0] - a[0, 0])
        items.append(
            np.repeat(
                [[v, a[1, 1], np.log(a[1, 2]), np.log(a[1, 2] / a[0, 2])]],
                len(a) - 2,
                axis=0,
            )
        )
    prefix = np.concatenate(items)
    x = prefix[:, 0] * z[:, 0]
    r = np.maximum(5.0, 60 - prefix[:, 1])
    return m.History(
        ids,
        w,
        np.c_[z[:, 0], prefix[:, :2], x, prefix[:, 2:]],
        z[:, 1:],
        -r * np.expm1(-x / r),
        np.r_[True, np.diff(ids) != 0],
        len(np.unique(ids)),
    )


def forecast(train, test):
    a, b = map(passages, [train, test])
    rate = m.slope(a.actual[:, 0], a.actual[:, 1], a.weights)
    day = m.slope(a.design[:, 0], a.actual[:, 1], a.weights)
    pred = {
        "zero": np.zeros(len(b.groups)),
        "passage": day * b.design[:, 0],
        "linear": rate * b.design[:, 3],
        "saturating": rate * b.saturation,
        "ridge": m.tuned(a, b, 1)[0],
        "local": m.local(b, 1),
    }
    return {
        "n_train": a.n,
        "n_test": b.n,
        "targets": len(b.groups),
        "mse": {k: b.losses((p - b.actual[:, 1]) ** 2).mean() for k, p in pred.items()},
    }


def build(folder):
    if sha256((HERE / "PASSAGE.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    root = sources.cache(folder)
    sturm, lee, _ = sources.h.read(root)
    us = HayflickParams.fit(sturm).beta_div
    kr = [(i, np.array(r["points"])[:, [1, 2, 3]]) for i, r in enumerate(lee)]
    fi = figure.traces(root)
    out = {"plan": PLAN, "figure": figure.PDF}
    for key, train, test, xt, yt in [
        ("to_oja", kr, fi, 0, 4),
        ("to_lee", fi, kr, 4, 0),
    ]:
        result = {"forecast": forecast(train, test)}
        for log, label in [(True, "log"), (False, "kb")]:
            for first in (False, True):
                a = changes(train, log, first=first, pixels=xt)
                b = changes(test, log, first=first, pixels=yt)
                result[label + ("_first" if first else "")] = conditional(
                    a, b, us if log else None
                )
        out[key] = result
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
