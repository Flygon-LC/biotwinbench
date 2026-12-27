"""Audit the 36 point gains with a direct regression of adjusted outcomes.

Uses the same assembled inputs. Does not import the prediction or scoring engine.
"""

import numpy as np


def blocks(data, train, rank):
    if rank:

        def convert(column):
            a = np.sort(column[train])
            return (
                np.searchsorted(a, column) + np.searchsorted(a, column, side="right")
            ) / (2 * len(a))

        data = np.stack([convert(c) for c in data.T], axis=1)
    return np.c_[np.ones(len(data)), data[:, :-2]], data[:, -2:]


def gain(source, destination, rank):
    x, b = blocks(source, slice(None), rank)
    residual = b - x @ (np.linalg.pinv(x) @ b)
    rho = np.corrcoef(residual.T)[0, 1]
    folds = np.random.default_rng(6101).permutation(len(destination)) % 5
    sse = np.zeros(2)
    for fold in range(5):
        train = folds != fold
        x, b = blocks(destination, train, rank)
        inv = np.linalg.pinv(x[train])
        r = b[train] - x[train] @ (inv @ b[train])
        weight = rho * np.linalg.norm(r[:, 0]) / np.linalg.norm(r[:, 1])
        for q, slope in enumerate((0.0, weight)):
            y = b[:, 0] - slope * b[:, 1]
            pred = x[~train] @ (inv @ y[train])
            sse[q] += np.linalg.norm(y[~train] - pred) ** 2
    return 100 * (1 - sse[1] / sse[0])


def check(raw, archive):
    errors = []
    for name in ("full", "common", "negative"):
        studies = raw[name]
        for rank in (False, True):
            table = archive[name + ("_rank" if rank else "_linear")]
            for i, key in enumerate(("uk", "spain")):
                for j, outcome in ((1 - i, "leukemia"), (2, "lines"), (3, "germany")):
                    point = gain(studies[i], studies[j], rank)
                    errors.append(abs(point - table[key][outcome][0]))
    if not np.isfinite(errors).all() or max(errors) > 1e-6:
        raise ValueError("Direct regression disagrees with archive")
    return max(errors)
