"""Evaluate local growth followed by a separate molecular rate, against refitted direct models."""

import json
import sys
from dataclasses import replace
from hashlib import sha256

import numpy as np

from .evaluate import HERE, HayflickParams, gain, m, panel, parse_sturm, sources

PLAN = "ea6087448132012d8e730c188a5da158794c70a9aae0189ed4d4a5afdf092467"


def rate(d):
    return min(0.0, m.slope(d.actual[:, 0], d.actual[:, 1], d.weights))


def folds(d):
    """No destination assay or division outcome of a test donor is passed to fit."""
    out = {}
    for tr, va in d.split():

        def put(k, v, group=va.groups[0]):
            out.setdefault(k, np.zeros(len(d.weights)))[d.groups == group] = v

        # All estimates below share the same outer split. Swapping the target
        # asks ridge_grid for molecular changes from only the five growth features.
        direct = replace(tr, actual=tr.actual[:, ::-1])
        g, penalty = m.tuned(tr, va, 0)
        put("growth", g)
        put("own_rate", rate(tr) * g)
        put(
            "matched", m.ridge_grid(direct, va, 0, False)[:, m.PENALTIES.index(penalty)]
        )
        for quad, name in [(False, "linear"), (True, "quadratic")]:
            put("direct_" + name, m.tuned(tr, va, 1, quad)[0])
            put("five_" + name, m.tuned(direct, va, 0, quad)[0])
        for col, name in [(0, "days"), (3, "speed_time")]:
            put(
                name,
                va.design[:, col]
                * m.slope(tr.design[:, col], tr.actual[:, 1], tr.weights),
            )
        put("curve", va.saturation)
        put("local_curve", rate(tr) * va.saturation)
        put("zero", 0.0)
    return out


def predict(parts, slope):
    p = parts.copy()
    g = p.pop("growth")
    curve = p.pop("curve")
    if slope is None:
        p["linked"] = p.pop("own_rate")
    else:
        p["linked"] = slope * g
        p["source_curve"] = slope * curve
    return p


def compare(d, source_rate=None, omitted_rates=()):
    parts = folds(d)
    p = predict(parts, source_rate)
    sq, scores = panel(d, 1, p)
    first = panel(d, 1, p, True)[1]
    omit = [panel(tr, 1, predict(folds(tr), source_rate))[1] for tr, _ in d.split()]
    from_source = [panel(d, 1, predict(parts, r))[1] for r in omitted_rates]
    draws = np.random.default_rng(6503).integers(d.n, size=(5000, d.n))
    checks = {}
    z = sq["linked"]
    for k, v in sq.items():
        if k == "linked":
            continue
        point = gain(v.mean(), z.mean())
        interval = np.percentile(gain(v[draws].mean(1), z[draws].mean(1)), [2.5, 97.5])
        diffs = [gain(s[k]["mse"], s["linked"]["mse"]) for s in omit]
        source_diffs = [gain(s[k]["mse"], s["linked"]["mse"]) for s in from_source]
        checks[k] = {
            "gain": point,
            "interval": interval.tolist(),
            "first_gain": gain(first[k]["mse"], first["linked"]["mse"]),
            "won": int((v > z).sum()),
            "min_omit_destination": min(diffs),
            "min_omit_source": min(source_diffs, default=None),
            "passes": bool(
                min(point, interval[0], *diffs, *source_diffs) > 0
                and scores[k]["mae"] > scores["linked"]["mae"]
            ),
        }
    return {
        "lines": d.n,
        "trajectories": d.nseries,
        "future_readings": len(d.groups),
        "source_rate": source_rate,
        "source_omissions": len(from_source),
        "scores": scores,
        "first": first,
        "checks": checks,
        "stable_direct": all(
            q["passes"] for name, q in checks.items() if name != "own_rate"
        ),
    }


def build(folder):
    if sha256((HERE / "RELAY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    root = sources.cache(folder)
    (src, dst, original, _), _ = sources.joined(root)
    b = m.History.make(dst)
    out = {"plan": PLAN}
    for tag, paths in [("workbook", src), ("original", original)]:
        a = m.History.make(paths)
        result = {}
        for key, t, d in [("forward", a, b), ("reverse", b, a)]:
            result[key] = compare(d, rate(t), [rate(tr) for tr, _ in t.split()])
        result["sturm_ts"] = compare(m.History.make(paths, 3))
        out[tag] = result
    sturm = parse_sturm(root / "sturm.csv")
    lines = sorted({s["line"] for s in sturm if s["tert"] == 0})
    out["korea_ts"] = compare(
        m.History.make(sources.korean(root)[1]),
        HayflickParams.fit(sturm).beta_div,
        [HayflickParams.fit(sturm, {k: 0}).beta_div for k in lines],
    )
    return out


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), indent=2, allow_nan=False))
