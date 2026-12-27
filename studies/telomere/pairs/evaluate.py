"""Aggregate-only comparison of matched observations on historical data."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from biotwinbench.simulators import telomere_pairs as model
from studies.telomere.clone import joins
from studies.telomere.rearrangement import sources
from studies.telomere.renew.sources import read

HERE = Path(__file__).parent
PLAN = "f949da635ee5e3a193f20b037ec6dac5688aaa680cf8822a2294b79e049be745"


def summarize(d):
    d = d[np.isfinite(d)]
    win = int((d > 0).sum())
    n = int((d != 0).sum())
    if not n:
        return {"pairs": len(d), "wins": win, "ties": len(d)}
    return {
        "pairs": len(d),
        "wins": win,
        "ties": len(d) - n,
        "mean": float(d.mean()),
        "rate": [win / n, *map(float, binomtest(win, n).proportion_ci())],
    }


def diff(y, p):
    return y[p[:, 0]] - y[p[:, 1]]


def report(y, p, x):
    s = summarize(diff(y, p))
    if len(p):
        s["imbalance"] = float(np.max(np.abs(diff(x, p).mean(0) / model.scale(x))))
        s["common_max"] = float(np.max(np.abs(diff(x, p)[:, :3] / model.scale(x)[:3])))
    return s


def score(x, y, z, pairs, seed):
    true = diff(y, pairs)
    errors = []
    order = []
    models = []
    for a in (x, np.column_stack((x, z))):
        est, fits = model.crossfit(a, y, pairs, seed)
        delta = diff(est, pairs)
        models.append(fits)
        errors.append((true - delta) ** 2)
        order.append(float((1 + np.sign(true * delta).mean()) / 2))
    a, b = errors
    gain = float(100 * (1 - b.mean() / a.mean()))
    info = {}
    if seed == 410:
        rng = np.random.default_rng(131)
        idx = rng.integers(len(a), size=(5000, len(a)))
        ci = 100 * (1 - b[idx].mean(1) / a[idx].mean(1))
        info = {
            "order": order,
            "selected": models,
            "gain": [gain, *np.percentile(ci, [2.5, 97.5]).tolist()],
            "mse": [float(a.mean()), float(b.mean())],
        }
    return gain, info


def build(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    ds, _ = read(folder, download)
    paths = sources.fetch(folder)
    u = sources.uk(paths)
    alt = u[:, 6]
    named = joins.records(paths["uk"], "EDfig8a", 1)
    counts = joins.records(paths["clinical"], "Table S3", 2)
    direct = [
        named[k]["Telomere_length_tumour_telomerecat"]
        for k in sorted(named)
        if counts[k]["number of SV"] != "NA"
    ]
    np.testing.assert_allclose(
        alt, [np.nan if v == "NA" else v for v in direct], equal_nan=True
    )
    result = {"plan": PLAN, "cohorts": {}}
    for name in ["uk", "spain", "missing", "germany"]:
        d = ds["uk" if name == "missing" else name]
        x, y, z = d["x"], d["y"], d["z"]
        g = d["group"]
        eligible = np.ones(len(y), bool)
        if name in ["uk", "missing"]:
            eligible = (g > 0) if name == "uk" else (g == 0)
            x = np.column_stack((x[:, :-1], g))
        if name == "spain":
            g = x[:, 4:7] @ np.array([1, 2, 4])
        for dose in [False, True]:
            keep = eligible & ((z > 0) if dose else True)
            xx, yy, zz, gg = x[keep], y[keep], z[keep], g[keep]
            h = zz > (np.median(zz) if dose else 0.0)
            key = name + ("_dose" if dose else "_present")
            row = {"eligible": len(yy), "high": int(h.sum())}
            result["cohorts"][key] = row
            p = model.match(xx, gg, h)
            for label, cap in [("tight", 0.5), ("main", 1.0), ("loose", 2.0)]:
                row[label] = report(yy, model.match(xx, gg, h, cap), xx)
            if name == "uk":
                row["alt"] = summarize(diff(np.log(alt[keep]), p))
            xn = np.delete(xx, 2, axis=1)
            row["negative"] = summarize(
                diff(xx[:, 2], model.match(xn, gg, h, common=2))
            )
            if len(p) >= 15:
                _, scores = score(xx, yy, zz, p, 410)
                gains = [score(xx, yy, zz, p, seed)[0] for seed in range(411, 431)]
                row["refit"] = {
                    **scores,
                    "positive": sum(v > 0 for v in gains),
                    "range": [min(gains), max(gains)],
                }
    return result
