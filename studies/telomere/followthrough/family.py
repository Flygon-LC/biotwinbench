"""Transport a single family coefficient across assays, with resampled source fits."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_followthrough import (
    family_predictions,
    family_state,
    slope,
)

from .evaluate import ROOT, SEED
from .pairs import folds
from .sources import families

NAMES = ["age", "imported", "local", "quadratic", "other", "both"]


def fit(source, ix, raw):
    e, _ = family_state(*source, ix, raw)
    return slope(e[ix, :2])


def score(target, ix, raw, beta, seed):
    f = folds(len(target[0]), seed)[ix]
    losses = np.empty((len(ix), 6))
    eo = np.empty((len(ix), 2))
    for j in range(5):
        train = ix[f != j]
        test = ix[f == j]
        e, scale = family_state(*target, train, raw)
        pred = family_predictions(e, train, beta)
        losses[f == j] = ((pred[test] - e[test, :1]) * scale) ** 2
        eo[f == j] = e[test, :2]
    return losses, eo


def transfer(source, target, raw, reps=2000):
    rng = np.random.default_rng(SEED + 49)
    ns, n = len(source[0]), len(target[0])
    beta = fit(source, np.arange(ns), raw)
    scores, es = zip(
        *(score(target, np.arange(n), raw, beta, SEED + j) for j in range(10)),
        strict=True,
    )
    avg = np.mean(scores, (0, 1))
    # Pairing check on age residuals. No re-estimation in this shuffle.
    ix = rng.permuted(np.tile(np.arange(n), (3999, 1)), axis=1)
    cross = np.mean([e[:, 0] * e[:, 1] for e in es])
    null = np.mean([(e[ix, 1] * e[:, 0]).mean(1) for e in es], axis=0)
    boot = []
    for j in range(reps):
        coeff = fit(source, rng.integers(ns, size=ns), raw)
        l, _ = score(target, rng.integers(n, size=n), raw, coeff, SEED + 10 + j)
        boot.append(l.mean(0))
    b = np.stack(boot)
    return {
        "n": n,
        "beta": beta,
        "loss": dict(zip(NAMES, avg.tolist(), strict=True)),
        "shuffle_p": float((1 + (beta * null >= beta * cross).sum()) / 4000),
        "imported_vs": {
            name: [
                float(100 * (1 - avg[1] / avg[k])),
                *map(float, np.quantile(100 * (1 - b[:, 1] / b[:, k]), [0.025, 0.975])),
            ]
            for k, name in enumerate(NAMES)
            if k != 1
        },
    }


def run(folder, download=False):
    data = families(folder, download)
    result = {
        key: {
            mode: transfer(data["us" if key == "cn" else "cn"], v, mode == "raw")
            for mode in ["rank", "raw"]
        }
        for key, v in data.items()
    }
    return json.loads(
        json.dumps(result, allow_nan=False), parse_float=lambda v: round(float(v), 7)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.folder.resolve().is_relative_to(ROOT.parents[2]):
        raise ValueError("Use external cache")
    result = run(args.folder, args.download)
    path = ROOT / "family.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise ValueError("Family mismatch")
        print("Family transfer reproduced")
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
