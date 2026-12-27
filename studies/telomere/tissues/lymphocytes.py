"""Masked contemporaneous 18-month change from Lin et al., tables 2–4.

This is a quadratic-form calculation on published correlations. It cannot test
a forecast that uses baseline observations only.
"""

import argparse
import json

import numpy as np

from biotwinbench.simulators.tissue_telomeres import conditional_weight, source_weight

from .evaluate import HERE, clean

# B, CD8+CD28-, CD8+CD28+, CD4+, mixed PBMC. Upper triangle in row order.
BASE = [0.414, 0.492, 0.614, 0.544, 0.074, 0.322, 0.336, 0.796, 0.572, 0.834]
END = [0.416, 0.683, 0.723, 0.713, 0.500, 0.401, 0.436, 0.868, 0.753, 0.785]
CHANGE = [0.12, 0.30, 0.27, 0.39, 0.55, 0.46, 0.34, 0.65, 0.43, 0.50]


def matrix(upper, n):
    r = np.eye(5)
    r[np.triu_indices(5, 1)] = upper
    r += np.triu(r, 1).T
    if np.linalg.eigvalsh(r).min() < 0:
        raise ValueError("invalid correlation matrix")
    return r[:n, :n]


def replay(n, evaluation, rho):
    base = matrix(BASE, n)
    test = matrix(evaluation, n)
    outcomes = []
    for k in range(n):
        s = [i for i in range(n) if i != k]
        r = base[np.ix_(s, s)]
        x = base[s, k]
        one = np.zeros(n - 1)
        one[x.argmax()] = x.max()
        rules = {
            "average": 1 / (n - 1),
            "frozen": conditional_weight(rho, n - 1),
            "baseline_sources": source_weight(r),
            "single": one,
            "baseline_ridge": np.linalg.solve(r + 0.1 * np.eye(n - 1), x),
        }
        scores = {}
        for name, w in rules.items():
            b = np.zeros(n)
            b[k] = -1
            b[s] = w
            scores[name] = b @ test @ b
        outcomes.append(scores)
    return {
        "normalized_mse": {k: np.mean([v[k] for v in outcomes]) for k in outcomes[0]},
        "by_target": outcomes,
    }


def run():
    rho = json.loads((HERE / "internal.json").read_text())["main"]["rho"]
    return {
        "doi": "10.1155/2016/5371050",
        "participants": 39,
        "adjusted_change": replay(4, CHANGE, rho),
        "level": replay(4, END, rho),
        "including_mixture": replay(5, CHANGE, rho),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    r = clean(run())
    if p.parse_args().check:
        if r != json.loads((HERE / "lymphocytes.json").read_text()):
            raise SystemExit("Mismatch with archive")
        print("Lymphocyte moment replay matches.")
    else:
        print(json.dumps(r, indent=2, allow_nan=False))
