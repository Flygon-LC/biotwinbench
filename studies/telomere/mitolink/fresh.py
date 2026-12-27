"""Commit to held-out forecasts from early culture measurements. Offline scoring only."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_mitolink as m

from . import batch, rate, sources
from .evaluate import HERE, comparison, gain

PLAN = "5c771d84f38096d86f174d63d8c159846fa85bdd8d0e0e54993f05d4163827ab"
EARLY = "donor,series,gap,elapsed,first,second,doublings"


def model(a):
    params = {}
    for k, growth in [("history", False), ("scaled", True)]:
        c = m.EarlyTransition.fit(a, growth)
        params[k] = {
            "intercept": c.intercept,
            "coefficients": c.coefficients.tolist(),
            "growth": growth,
            "penalty": c.penalty,
        }
    p = m.GRID[m.tune(a, batch.BASE, True)]
    x = m.features(a, batch.BASE, True)
    mean = a.w @ x
    sd = np.sqrt(a.w @ (x - mean) ** 2)
    inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-10)
    z = (x - mean) * inv
    coef = inv * np.linalg.solve(
        z.T @ (a.w[:, None] * z) + p * np.eye(x.shape[1]),
        z.T @ (a.w * (a.y - a.w @ a.y)),
    )
    params["quadratic"] = {
        "intercept": a.w @ a.y - mean @ coef,
        "coefficients": coef.tolist(),
        "penalty": p,
    }
    params["days"] = m.RateClock.fit(a.x[:, 0], a.x[:, 1], a.y, a.w, 0).slope
    return params


def apply_one(params, days, gap, y, v, s):
    linear = m.EarlyTransition(**params["history"])
    growth = m.EarlyTransition(**params["scaled"])
    base = np.column_stack(
        [days, np.log(days), gap, days + gap, y, y * np.minimum(3, days / gap)]
    )
    i, j = np.triu_indices(6)
    quad = params["quadratic"]
    return {
        "zero": np.zeros_like(y),
        "days": days * params["days"],
        "history": linear.forecast(days, gap, y),
        "quadratic": quad["intercept"]
        + np.c_[base, base[:, i] * base[:, j]] @ quad["coefficients"],
        "typical": growth.forecast(days, gap, y, 1, 1),
        "scaled": growth.forecast(days, gap, y, v, s),
    }


def build(folder):
    if sha256((HERE / "FRESH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Protocol mismatch")
    root = sources.cache(folder)
    a = rate.fixed(sources.sturm(root))
    b = rate.fixed(sources.salpea(root)[0])
    output = {"plan": PLAN}
    for name, d, t in (("sturm", a, b), ("salpea", b, a)):
        params = output[name] = model(d)
        from .shift import scale

        p = apply_one(params, t.x[:, 0], t.x[:, 4], t.x[:, 6], t.x[:, 1], scale(t))
        original = batch.forecasts(d, t)
        for k in ("history", "scaled", "days", "quadratic"):
            np.testing.assert_allclose(
                p[k],
                original["history_quad" if k == "quadratic" else k],
                rtol=1e-9,
                atol=1e-11,
            )
    return output


def read(path, header):
    if path.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use a private directory outside the checkout")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f, strict=True)
        cols = header.split(",")
        if next(rows, None) != cols:
            raise ValueError("Unexpected columns")
        data = {}
        for row in rows:
            if len(row) != len(cols) or not all(x.strip() == x and x for x in row):
                raise ValueError("Malformed row")
            key = row[cols.index("series")]
            if key in data:
                raise ValueError("Duplicate series")
            data[key] = row
    return data


def positive(x):
    try:
        t = np.asarray(x, float)
    except ValueError:
        raise ValueError("Non-numeric measurement") from None
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError("Positive finite measurements required")
    return t


def freeze(early):
    cards = (HERE / "coefficients.json").read_bytes()
    data = json.loads(cards)
    if (
        data["plan"] != PLAN
        or sha256((HERE / "FRESH.md").read_bytes()).hexdigest() != PLAN
    ):
        raise ValueError("Protocol mismatch")
    rows = read(early, EARLY)
    keys = sorted(rows)
    _, ids = np.unique([rows[k][0] for k in keys], return_inverse=True)
    if len(set(ids)) < 3:
        raise ValueError("Need at least three independent donors")
    gap, days, first, second, dg = positive([rows[k][2:] for k in keys]).T
    w = m.weights(ids, np.arange(len(ids)))
    speed = dg / gap
    s = np.exp(w @ np.log(speed))
    inputs = (days, gap, np.log(second) - np.log(first), speed, s)
    models = [apply_one(data[k], *inputs) for k in ("salpea", "sturm")]
    forecasts = {key: (models[0][key] + models[1][key]) / 2 for key in models[0]}
    if any(not np.isfinite(p).all() for p in forecasts.values()):
        raise ValueError("Non-finite forecast")
    # Hash exact inputs and model source, not architecture-dependent floating point outputs.
    files = [
        cards,
        Path(__file__).read_bytes(),
        Path(m.__file__).read_bytes(),
        (HERE / "evaluate.py").read_bytes(),
    ]
    parts = [sha256(x).hexdigest() for x in files]
    digest = sha256(
        json.dumps([parts, rows], sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()
    return digest, keys, ids, second, forecasts


def score(early, later, digest):
    actual, keys, ids, second, p = freeze(early)
    if actual != digest:
        raise ValueError("Forecast commitment mismatch")
    rows = read(later, "series,later")
    if set(rows) != set(keys):
        raise ValueError("Outcome rows must match the frozen series exactly")
    y = np.log(positive([rows[k][1] for k in keys])) - np.log(second)

    def losses(val):
        return np.bincount(ids, val) / np.bincount(ids)

    err = {k: losses((v - y) ** 2) for k, v in p.items()}
    mae = {k: losses(abs(v - y)).mean() for k, v in p.items()}
    checks = {}
    for k, v in err.items():
        if k == "scaled":
            continue
        z = err["scaled"]
        if (v > 0).sum() != len(v):
            checks[k] = {
                "passes": False,
                "reason": "Zero donor loss makes relative resampling undefined",
            }
            continue
        item = checks[k] = comparison(v, z)
        ix = np.arange(len(v))
        item["min_omission"] = min(gain(v[ix != i].sum(), z[ix != i].sum()) for i in ix)
        item["passes"] = bool(
            item["interval"][0] > 0
            and item["min_omission"] > 0
            and mae["scaled"] < mae[k]
        )
    return {
        "donors": len(set(ids)),
        "series": len(keys),
        "mse": {k: v.mean() for k, v in err.items()},
        "mae": mae,
        "checks": checks,
        "passes": all(c["passes"] for c in checks.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("early", type=Path)
    parser.add_argument("--later", type=Path)
    parser.add_argument("--digest")
    args = parser.parse_args()
    if args.action == "freeze":
        if args.later or args.digest:
            parser.error("Provide only early measurements for freeze")
        print(freeze(args.early)[0])
    else:
        if not (args.later and args.digest):
            parser.error("Provide both --later and --digest")
        print(
            json.dumps(
                score(args.early, args.later, args.digest), indent=2, allow_nan=False
            )
        )
