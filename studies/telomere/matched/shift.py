"""Paired changes, tissue contrasts and read-level positive controls."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_matched import (
    alignment,
    center,
    deviations,
    refit,
    slope,
)

from .study import HERE, load, others, profile, verify

LOCK = "08343469b11fd9ab3ef72be41abf699738f016d7cc6bbce64974cb5d7d78dbac"


def shift_table(matrix):
    n = len(matrix)
    obs = matrix.sum(1)
    if n == 6:
        signs = np.array(list(product([-1, 1], repeat=6)))
        add = 0
    else:
        signs = np.random.default_rng(97641).choice([-1, 1], size=(9999, n))
        add = 1
    null = np.sum((signs @ matrix) * signs, axis=1) / n
    return {
        "mean": obs.mean(),
        "wins": int((obs > 0).sum()),
        "pairs": n,
        "p": (np.sum(null >= obs.mean() - 1e-14) + add) / (len(null) + add),
    }


def relative(a, b):
    n = len(a)
    w = np.random.default_rng(102434).multinomial(n, np.full(n, 1 / n), size=20000)
    return {
        "gain": 100 * (1 - a.mean() / b.mean()),
        "wins": int((a < b).sum()),
        "bounds": np.percentile(100 * (1 - (w @ a) / (w @ b)), [2.5, 97.5]).tolist(),
    }


def tissue(p):
    preds = refit(*p)
    y = center(p[1], p[-1])
    loss = {k: ((v - y) ** 2).sum(1) / p[-1].sum(1) for k, v in preds.items()}
    return {
        "rmse": {k: np.sqrt(x.mean()) for k, x in loss.items()},
        "vs_destination": {
            k: relative(loss["destination"], loss[k])
            for k in ["source", "halfway", "zero", "scale"]
        },
        "vs_tissue_fit": {
            k: relative(loss["tissue_fit"], loss[k])
            for k in ["source_fit", "pooled_fit"]
        },
    }


def external(src, dst):
    x, y, _, m = src
    raw = center(y - x, m).sum(0) / m.sum(0).clip(min=1)
    a, b, _, mask = dst
    use = mask & m.any(0)
    score = (center(b - a, use) * center(raw[None, :], use)).sum(1) / use.sum(1)
    return {"pairs": len(score), "mean": score.mean(), "wins": int((score > 0).sum())}


def five(data):
    rng = np.random.default_rng(1106)
    mask = profile(data, 10)[-1]
    counts = mask * 5
    blocks = []
    scores = {k: [] for k in ["source_repeat", "dest_repeat", "forward", "reverse"]}
    for _ in range(100):
        means = np.zeros((2, 2, *mask.shape))
        for i, j in zip(*np.where(mask), strict=True):
            for k in range(2):
                values = rng.choice(data[i][k][j], size=10, replace=False).reshape(2, 5)
                means[k, :, i, j] = np.log(values.mean(1))
        (a, b), (c, d) = means
        blocks.append(alignment(a, c, counts, mask))
        for k, (x, y) in zip(scores, [(a, b), (c, d), (a, c), (c, a)], strict=True):
            base, dx = deviations(x, y, counts, mask)
            truth = center(y, mask) - base
            factors = []
            for idx in range(len(mask)):
                z = [np.delete(v, idx, axis=0) for v in [x, y, counts, mask]]
                factors.append(slope(*z))
            error = truth - np.array(factors)[:, None] * dx
            scores[k].append(
                np.array([(z**2).sum(1) / mask.sum(1) for z in [error, truth]])
            )
    return {
        "direction": shift_table(np.mean(blocks, axis=0)),
        "refit": {k: relative(*np.mean(v, axis=0)) for k, v in scores.items()},
    }


def run(a, b, d):
    verify((HERE / "SHIFT.md").read_bytes(), LOCK)
    out = {}
    for k, data, extra in [("colon", a, d), ("skin", d, a)]:
        p = profile(data)
        out[k] = {
            "forward": tissue(p),
            "reverse": tissue(profile(data, reverse=True)),
            "direction": shift_table(alignment(*p)),
            "deep": shift_table(alignment(*profile(data, 10))),
            "external": external(profile(extra), p),
            "five": five(data),
        }
    out["alternate"] = shift_table(alignment(*profile(b)))
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda x: round(float(x), 9)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    v = run(*load(args.folder, False), others(args.folder, False)[1])
    (HERE / "shift.json").write_text(json.dumps(v, sort_keys=True, indent=2) + "\n")
