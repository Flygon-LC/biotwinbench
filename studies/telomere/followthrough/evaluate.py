"""Evaluate all pinned comparisons locally and export aggregate losses."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import KFold, StratifiedKFold

from biotwinbench.simulators.telomere_followthrough import (
    features,
    predict,
    residuals,
    slope,
)

from .sources import DATA, read

ROOT = Path(__file__).resolve().parent
SEED = 473810
REPEATS = 10


def samples(n, seed=SEED):
    return np.random.default_rng(seed).integers(n, size=(4000, n), dtype=np.int32)


def stats(x):
    return [float(np.mean(x)), *map(float, np.quantile(x, [0.025, 0.975]))]


def gain(reference, model, ix):
    def delta(a, b):
        return 100 * (1 - b / a)

    return [
        float(delta(reference.mean(), model.mean())),
        *map(
            float,
            np.quantile(
                delta(reference[ix].mean(1), model[ix].mean(1)), [0.025, 0.975]
            ),
        ),
    ]


def splits(y, binary, k, seed):
    cls = StratifiedKFold if binary else KFold
    return cls(k, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y if binary else None
    )


def marker(d, slopes, controls=None):
    age, t, m = [d[k] for k in ("age", "t", "m")]
    n = len(t)

    def adjust(train):
        return residuals(age, t, m, train, controls)

    full = adjust(np.arange(n))
    ix = samples(n)
    fixed = {**slopes, "age": 0.0}
    rng = np.random.default_rng(SEED)
    losses = {k: np.zeros(n) for k in [*fixed, "local"]}
    pairs = []
    for r in range(REPEATS):
        e = np.zeros_like(full)
        for train, test in splits(age, False, 5, SEED + r):
            z = adjust(train)
            e[test] = z[test]
            for k, v in {**fixed, "local": slope(z[train])}.items():
                losses[k][test] += (z[test, 0] - v * z[test, 1]) ** 2 / REPEATS
        pairs.append(e)
    groups = [np.where(age // 10 == b)[0] for b in np.unique(age // 10)]
    shuffle = np.tile(np.arange(n), (999, 1))
    for g in groups:
        shuffle[:, g] = rng.permuted(shuffle[:, g], axis=1)
    dot = np.array([np.mean(e[:, 0] * e[:, 1]) for e in pairs]).mean()
    null = np.mean([np.mean(e[:, 0] * e[shuffle, 1], axis=1) for e in pairs], axis=0)
    result = {
        "n": n,
        "slope": slope(full),
        "residual_r": float(np.corrcoef(full.T)[0, 1]),
        "loss": {k: float(v.mean()) for k, v in losses.items()},
    }
    for k, v in losses.items():
        if k == "age":
            continue
        result[k] = {
            "vs_age": gain(losses["age"], v, ix),
            "vs_local": gain(losses["local"], v, ix),
        }
        if k in slopes:
            result[k]["shuffle_p"] = float(
                (1 + np.sum(fixed[k] * null >= fixed[k] * dot)) / 1000
            )
    return result


def cross(d, link, binary, clock=False):
    ok = np.isfinite(d["y"])
    d = {k: v[ok] for k, v in d.items()}
    y = d["y"]
    losses = {}
    for r in range(REPEATS):
        for j, (train, test) in enumerate(splits(y, binary, 5, SEED + r)):
            tuning = {}
            for a, b in splits(y[train], binary, 4, SEED + 100 + 5 * r + j):
                first, second = train[a], train[b]
                for k, x in features(d, first, link, clock).items():
                    p = predict(x, y, first, second, binary)
                    tuning[k] = tuning.get(k, 0) + np.sum((p - y[second, None]) ** 2, 0)
            for k, x in features(d, train, link, clock).items():
                pred = predict(x, y, train, test, binary)[:, np.argmin(tuning[k])]
                losses.setdefault(k, np.zeros(len(y)))[test] += (
                    pred - y[test]
                ) ** 2 / REPEATS
    ix = samples(len(y))
    return {
        "n": len(y),
        "loss": {k: float(v.mean()) for k, v in losses.items()},
        "vs_baseline": {
            k: gain(losses["baseline"], v, ix)
            for k, v in losses.items()
            if k != "baseline"
        },
        "linked_vs": {
            k: gain(losses[k], losses["linked"], ix)
            for k in ("baseline", "both", "quadratic")
        },
    }


def crossover(d, link):
    tt, a, mm, b = d["cycles"].T
    rng = np.random.default_rng(SEED)
    rt = rng.permuted(np.tile(tt, (2000, 1)), axis=1)
    rm = rng.permuted(np.tile(mm, (2000, 1)), axis=1)

    def ranks(x):
        v = rankdata(x, axis=1)
        return (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)

    out = {}
    for k, x, y in [
        ("published", a, b),
        ("swapped", b, a),
        ("both36", a, a),
        ("bothB2", b, b),
    ]:
        e = marker({**d, "t": x - tt, "m": y - mm}, {"cn": link})
        e["artificial_r"] = stats((ranks(x - rt) * ranks(y - rm)).mean(1))
        e["observed_r"] = float(np.corrcoef(rankdata(x - tt), rankdata(y - mm))[0, 1])
        out[k] = e
    out["adjusted"] = marker(d, {"cn": link}, np.c_[a, b])
    c = d["cycles"]
    med = np.median(c, 0)
    mask = (abs(c - med) <= 3 * 1.4826 * np.median(abs(c - med), 0)).all(1)
    out["trimmed"] = marker({k: v[mask] for k, v in d.items()}, {"cn": link})
    return out


def evaluate(folder, download):
    ds = {k: read(folder, k, download) for k in DATA}
    links = {
        k: slope(residuals(d["age"], d["t"], d["m"], np.arange(len(d["age"]))))
        for k, d in ds.items()
    }
    m = {
        k: marker(d, {j: x for j, x in links.items() if j != k}) for k, d in ds.items()
    }
    c = crossover(ds["de"], links["cn"])
    results = {
        "marker": m,
        "assay": c,
        "outcomes": {
            k: cross(ds[k[:2]], links["cn"], k != "de", k == "it_clock")
            for k in ("de", "it", "it_clock")
        },
    }
    return json.loads(
        json.dumps(results, allow_nan=False), parse_float=lambda v: round(float(v), 7)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.folder.resolve().is_relative_to(ROOT.parents[2]):
        raise ValueError("Cache outside the checkout")
    os.umask(0o077)
    result = evaluate(args.folder, args.download)
    path = ROOT / "results.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise ValueError("Replay mismatch")
        print("All comparisons reproduced")
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
