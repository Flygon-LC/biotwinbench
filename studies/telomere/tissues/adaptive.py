"""Post-scoring test of estimating the shared factor from source pairs only."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.tissue_telomeres import (
    SITES,
    TARGETS,
    Calibration,
    internal_signal,
    pooled_correlation,
    source_weight,
    sources_for,
)

from .evaluate import HERE, clean, compare
from .sources import load
from .transfer import EXTERNAL


def adaptive_score(c, train, test, targets, rho):
    corr = {}
    for s, t in combinations(targets, 2):
        x, y = np.array(
            [
                (c.residual(d, s), c.residual(d, t))
                for d in train
                if s in d.readings
                and t in d.readings
                and d.readings[s][0] != d.readings[t][0]
            ]
        ).T
        corr[s, t] = corr[t, s] = np.corrcoef(x, y)[0, 1]
    err = np.full((len(test), len(targets), 4), np.nan)
    for i, d in enumerate(test):
        for j, k in enumerate(targets):
            src = sources_for(d, k, targets)
            if not src:
                continue
            r = np.array([[1.0 if s == t else corr[s, t] for s in src] for t in src])
            a = c.baseline(d, k)
            b = sum(c.residual(d, s) for s in src) * c.scales[k]
            err[i, j] = (
                np.array(
                    [
                        a,
                        internal_signal(c, d, k, rho, targets),
                        a + b / len(src),
                        a + source_weight(r) * b,
                    ]
                )
                - d.readings[k][1]
            )
    return compare(err, ("nuisance", "frozen", "mean", "adaptive"), "adaptive", targets)


def run(folder):
    train, _, test = load(folder)
    test = [d for d in test if not any(d.eligible(k) for k in TARGETS)]
    c = Calibration.fit(train, True, SITES)
    rho = pooled_correlation(c, train)
    first = adaptive_score(c, train, test, TARGETS, rho)
    train, _, test = load(folder, labels=EXTERNAL)
    targets = tuple(EXTERNAL.values())
    return {
        "original": first,
        "additional": adaptive_score(
            Calibration.fit(train, True, targets), train, test, targets, rho
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    r = clean(run(args.directory))
    if args.check:
        if r != json.loads((HERE / "adaptive.json").read_text()):
            raise SystemExit("Mismatch with archive")
        print("Adaptive replay matches.")
    else:
        print(json.dumps(r, indent=2, allow_nan=False))
