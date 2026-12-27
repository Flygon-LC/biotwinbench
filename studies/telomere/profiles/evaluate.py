"""Paired tests across studies with locked contrasts and mask-preserving relabelings."""

import json
from itertools import permutations

import numpy as np

from biotwinbench.simulators.telomere_profiles import (
    CELLS,
    controls,
    covariance,
    weights,
)

from .sources import load


def gain(m, c):
    return 100 * (1 - m / c)


def score(delta, b):
    return np.square(delta - delta @ b.swapaxes(-2, -1))


def models(cov):
    return {
        "profile": weights(cov),
        "ols": weights(cov, 0, False),
        "exact": weights(cov, 0),
    }


def mean(e, j):
    return e[..., j].mean(axis=(-1, -2))


def bootstrap(sheets, delta, fixed, n=5000):
    rng = np.random.default_rng(47435)
    out = {name: [] for name in ("profile", "ols", "exact", *fixed)}
    for start in range(0, n, 100):
        size = min(n - start, 100)
        cov = covariance(
            *(x[rng.integers(len(x), size=(size, len(x)))] for x in sheets)
        )
        idx = rng.integers(len(delta), size=(size, len(delta)))
        for name, b in models(cov).items():
            out[name].append(score(delta[idx], b))
        for name, x in fixed.items():
            out[name].append(x[idx])
    return {k: np.concatenate(v) for k, v in out.items()}


def evaluate(sheets, delta, clean, n=5000):
    cov = covariance(*sheets)
    b = weights(cov)
    fixed = {k: (delta - x) ** 2 for k, x in controls(delta).items()}
    errors = {**fixed, **{name: score(delta, v) for name, v in models(cov).items()}}
    boot = bootstrap(sheets, delta, fixed, n)
    base = errors["profile"]
    simple = errors["mean"]
    report = {
        "development": list(map(len, sheets)),
        "pairs": len(delta),
        "clean": int(clean.sum()),
        "draws": n,
        "weights": b.tolist(),
    }
    for name, j in [("subsets", slice(0, 4)), ("total", slice(4, 5))]:
        losses = {k: mean(x, j) for k, x in errors.items()}
        comparisons = {}
        for key, val in losses.items():
            if key == "profile":
                continue
            bounds = np.percentile(
                gain(mean(boot["profile"], j), mean(boot[key], j)), [2.5, 97.5]
            )
            comparisons[key] = [float(gain(losses["profile"], val)), *bounds.tolist()]
        shuffled = []
        for p in permutations(range(4)):
            ids = [*p, 4]
            shifted = b[ids, :][:, ids]
            shuffled.append(mean(score(delta, shifted), j))
        g = [
            gain(mean(score(delta, weights(covariance(s))), j), mean(simple, j))
            for s in sheets
        ]
        omit = [
            gain(
                mean(base[i != np.arange(len(delta))], j),
                mean(simple[i != np.arange(len(delta))], j),
            )
            for i in range(len(delta))
        ]
        clear = gain(mean(base[clean], j), mean(simple[clean], j))
        rank = int(np.sum(np.array(shuffled) <= shuffled[0] + 1e-12))
        report[name] = {
            "rmse": {k: float(v**0.5) for k, v in losses.items()},
            "gain": comparisons,
            "placement_of_24": rank,
            "per_sheet": list(map(float, g)),
            "without_flags": float(clear),
            "worst_omission": float(min(omit)),
            "passed": bool(
                rank == 1
                and min(*g, clear) > 0
                and all(c[1] > 0 for c in comparisons.values())
            ),
        }
    report["by_target"] = {
        label: {k: float(np.sqrt(x[:, i].mean())) for k, x in errors.items()}
        for i, label in enumerate(CELLS)
    }
    return report


def run(folder, download=False):
    return evaluate(*load(folder, download))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
