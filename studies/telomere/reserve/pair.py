"""Held-pair diagnostic for increasing response surfaces. No outcome-tuned interpolation."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .bound import increasing
from .portability import HERE, clean, gain, observations
from .sources import verify

PLAN = "6d2af251a19ff0056ef069bff124b019126f23ffd2c467563053a0c873a1e266"


def extend(train, labels, query):
    fit = increasing(train, labels)
    low = (train[None, :, :] <= query[:, None, :]).all(2)
    high = (train[None, :, :] >= query[:, None, :]).all(2)
    return (
        np.where(low, fit, fit.min()).max(1) + np.where(high, fit, fit.max()).min(1)
    ) / 2


def crossfit(x, y, offset, ix):
    preds = []
    for i, j in zip(*ix, strict=True):
        train = ~np.isin(np.arange(len(y)), [i, j])
        q = [i, j]
        a = extend(x[train], (y - offset)[train], x[q]) + offset[q]
        preds.append(a[0] - a[1])
    return np.array(preds)


def report(folder, p):
    age, _, _, x, ta, y = observations(folder, p)
    n = len(y)
    i, j = ix = np.triu_indices(n, 1)
    v = y[i] - y[j]
    reference = -0.2 * (age[i] - age[j])
    r = reference - v
    counts = np.random.default_rng(6601).multinomial(n, np.full(n, 1 / n), size=10000)
    weights = counts[:, i] * counts[:, j]
    keep = np.arange(n)[:, None]
    omit = (keep != i) & (keep != j)
    output = {"age_mse": np.mean(r * r)}
    for name, u in {
        "length": x[:, None],
        "activity": ta[:, None],
        "both": np.column_stack([x, ta]),
    }.items():
        for adjusted in (False, True):
            pred = crossfit(u, y, -0.2 * age if adjusted else 0 * age, ix)
            e = pred - v
            m = pred - reference
            a = -200 * (m @ r) / (r @ r)
            b = 100 * (m @ m) / (r @ r)
            w = np.clip(a / (2 * b), 0, 1) if b else 0.0
            output[("age_plus_" if adjusted else "") + name] = {
                "mse": np.mean(e**2),
                "mae": np.mean(abs(e)),
                "gain": gain(r @ r, e @ e),
                "interval": np.percentile(
                    gain(weights @ (r * r), weights @ (e * e)), [2.5, 97.5]
                ),
                "omit": np.percentile(gain(omit @ (r * r), omit @ (e * e)), [0, 100]),
                "curve": [a, b],
                "best_weight": w,
                "best_gain": w * (a - b * w),
            }
    return output


def run(cache):
    if sha256((HERE / "PAIR.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan")
    root = verify(cache)
    return clean(
        {"plan": PLAN, "disc": report(root, "P1"), "disc_later": report(root, "P3")}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run(args.cache)
    if args.check:
        if data != json.loads((HERE / "pair.json").read_text()):
            raise ValueError("pair results differ")
        print("Pair exclusions and all age blends reproduced.")
    else:
        print(json.dumps(data, allow_nan=False, indent=2))
