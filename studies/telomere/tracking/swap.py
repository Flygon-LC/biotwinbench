"""Estimate the exact expected error with unrelated people's readings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from studies.telomere.inheritance.evaluate import clean
from studies.telomere.tissues.sources import verify

from .batch import FILE, FILES, METHODS, fit, joint_matrix, load
from .evaluate import HERE

PLAN = "1cd6a7a3e925acf1b8302df6ccffb10e3d2d08e13db0c95ac638b9ae4da8fd05"


def contributions(local, matrix, y, family):
    ok = family[:, None] != family
    keep = ok.any(1)
    se = (matrix - y[:, None]) ** 2
    swapped = (se * ok).sum(1) / np.maximum(1, ok.sum(1))
    return np.c_[(local - y) ** 2, se.diagonal(), swapped][keep]


def score(z, x, y, g, family):
    if any(len(np.unique(g[family == k])) != 1 for k in np.unique(family)):
        raise ValueError("Family crosses groups")
    total = []
    n = 0
    for k in np.unique(g):
        h = g == k
        if len(np.unique(family[h])) < 2:
            continue
        local = fit(z, y, g, k, False)
        matrix = joint_matrix(z, x, y, g, k)
        rows = contributions(local, matrix, y[h], family[h])
        n += len(rows)
        total.append(rows.sum(0))
    v = np.asarray(total)
    sums = v.sum(0)
    b = len(v)
    draws = (
        np.random.default_rng(7901).multinomial(b, np.full(b, 1 / b), size=10000) @ v
    )

    def summary(fn):
        boot = fn(*draws.T)
        estimate = fn(*sums)
        omit = fn(*(sums - v).T)
        return {
            "gain": estimate,
            "paired": np.percentile(boot, [2.5, 97.5]).tolist(),
            "worst_drop": omit.min(),
        }

    out = {
        "n": n,
        "groups": b,
        "mse": (sums / n).tolist(),
        "matched": summary(lambda a, b, c: 100 * (1 - b / a)),
        "unrelated": summary(lambda a, b, c: 100 * (1 - c / a)),
        "correct_vs_wrong": summary(lambda a, b, c: 100 * (1 - b / c)),
    }
    if sums[0] > sums[1]:
        if np.all(draws[:, 0] > draws[:, 1]) and np.all(
            sums[0] - v[:, 0] > sums[1] - v[:, 1]
        ):
            out["retained"] = summary(lambda a, b, c: 100 * (a - c) / (a - b))
        else:
            out["retained"] = {"gain": 100 * (sums[0] - sums[2]) / (sums[0] - sums[1])}
    return out


def study(folder):
    if hashlib.sha256((HERE / "SWAP.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    path = verify(folder, False, FILES) / FILE
    out = {"plan": PLAN}
    for adj in [False, True]:
        z, g, family, signals = load(path, adj)
        for k, v in zip(["adjusted"] if adj else METHODS, signals, strict=True):
            out[k] = {
                name: score(z, v[1 - i], v[i], g, family)
                for name, i in (("blood", 0), ("cheek", 1))
            }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = json.dumps(clean(study(o.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "swap.json"
    if o.check:
        if path.read_text() != body:
            raise SystemExit("Unrelated-assignment comparison changed")
        print("Unrelated-assignment comparison matches.")
    else:
        path.write_text(body)
