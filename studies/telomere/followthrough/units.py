"""Evaluate calibration on unchanged native measurements."""

import argparse
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_followthrough import native_predictions

from .evaluate import ROOT, SEED
from .family import NAMES, fit
from .pairs import folds
from .sources import families

CONTROLS = NAMES + ["constant42", "median", "raw_local"]


def score(target, ix, beta, seed):
    f = folds(len(target[0]), seed)[ix]
    err = np.empty((len(ix), len(CONTROLS)))
    for k in range(5):
        test = ix[f == k]
        pred = native_predictions(*target, ix[f != k], beta)
        err[f == k] = pred[test] - target[1][test, :1]
    return np.stack([abs(err).mean(0), (err**2).mean(0)])


def runone(data, source, target, reps=2000):
    rng = np.random.default_rng(SEED + 49)
    ns, n = len(data[source][0]), len(data[target][0])
    beta = fit(data[source], np.arange(ns), False)
    avg = np.mean(
        [score(data[target], np.arange(n), beta, SEED + j) for j in range(10)], axis=0
    )
    boot = []
    for j in range(reps):
        v = fit(data[source], rng.integers(ns, size=ns), False)
        boot.append(score(data[target], rng.integers(n, size=n), v, SEED + 10 + j))
    b = np.stack(boot)
    out = {}
    for i, name in enumerate(("mae", "mse")):
        out[name] = {
            "loss": dict(zip(CONTROLS, avg[i].tolist(), strict=True)),
            "imported_vs": {
                model: [
                    float(100 * (1 - avg[i, 1] / avg[i, k])),
                    *map(
                        float,
                        np.quantile(
                            100 * (1 - b[:, i, 1] / b[:, i, k]), [0.025, 0.975]
                        ),
                    ),
                ]
                for k, model in enumerate(CONTROLS)
                if k != 1
            },
        }
    return out


def run(folder):
    d = families(folder)
    result = {k: runone(d, s, k) for s, k in [("us", "cn"), ("cn", "us")]}
    return json.loads(
        json.dumps(result, allow_nan=False), parse_float=lambda v: round(float(v), 7)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run(args.folder)
    path = ROOT / "units.json"
    if args.check:
        if result != json.loads(path.read_text()):
            raise ValueError("Unit conversion mismatch")
        print("Calibration reproduced")
    else:
        path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
