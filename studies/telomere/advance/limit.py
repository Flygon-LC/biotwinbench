"""Hindsight comparison using the four published group totals and no pixel calibration."""

from hashlib import sha256
from itertools import combinations

import numpy as np

from biotwinbench.simulators import telomere_advance as m

from . import sources as s

PLAN = "fde1ed17b4adb2340b6454d4d7b5be4051aad570ddf4cd24366cf834a03b3077"
REFERENCE = np.array([160, 64, 149, 39]) / 412


def loss(category, y):
    # Empirical conditional frequencies minimize the Brier score within each cell.
    _, idx = np.unique(category, return_inverse=True)
    a = np.bincount(idx * 4 + y, minlength=(idx.max() + 1) * 4).reshape(-1, 4)
    return 1 - ((a * a).sum(1) / a.sum(1)).sum() / len(y), int(len(y) - a.max(1).sum())


def stats(d):
    h, k, x, y = d[:, :4].T
    floor, wrong = loss(h * 4 + k, y)
    actual = m.encode(y, 4)
    start = m.encode(x, 4)
    curve = [
        np.mean(np.sum(a * b, 1))
        for a, b in [
            (REFERENCE - actual, REFERENCE - actual),
            (2 * (REFERENCE - actual), start - REFERENCE),
            (start - REFERENCE, start - REFERENCE),
        ]
    ]
    low, mid, high = curve
    roots = np.sort(np.roots([high, mid, low - floor]))
    if np.iscomplexobj(roots):
        raise ValueError("No such interval")
    error = low + mid / 2 + high / 4
    return {
        "n": len(y),
        "curve": curve,
        "floor": floor,
        "wrong": wrong,
        "half": error,
        "mistakes": int((x != y).sum()),
        "interval": roots.tolist(),
        "margin": floor - error,
        "percent": 100 * (1 - error / floor),
    }


def margin(d):
    h, k, x, y = d[:, :4].T
    floor, _ = loss(h * 4 + k, y)
    return floor - m.brier(m.encode(y, 4), (m.encode(x, 4) + REFERENCE) / 2).mean()


def describe(values):
    return {
        "n": len(values),
        "wins": int(np.sum(np.asarray(values) > 0)),
        "range": np.percentile(values, [0, 2.5, 50, 97.5, 100]).tolist(),
    }


def errors(d, col, options):
    results = []
    for i in range(len(d)):
        for j in options:
            if col < 2 and j == d[i, col]:
                continue
            v = d.copy()
            v[i, col] = j if col < 2 else j ^ v[i, col]
            results.append(margin(v))
    return describe(results)


def run(folder, download=False):
    if sha256((s.HERE / "LIMIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    d = s.longitudinal(s.image(s.verify(folder, download), 11))
    rng = np.random.default_rng(5611)
    n = len(d)
    return {
        "plan": PLAN,
        "second": stats(d),
        "last": stats(d[:, [0, 1, 2, 4]]),
        "pairs": stats(d[d[:, 5] == 2]),
        "single": describe([margin(np.delete(d, i, axis=0)) for i in range(n)]),
        "double": describe(
            [margin(np.delete(d, ix, axis=0)) for ix in combinations(range(n), 2)]
        ),
        "initial": errors(d, 2, [1, 2]),
        "later": errors(d, 3, [1, 2]),
        "histology": errors(d, 0, range(6)),
        "marker": errors(d, 1, range(4)),
        "bootstrap": describe([margin(d[j]) for j in rng.integers(n, size=(10000, n))]),
    }
