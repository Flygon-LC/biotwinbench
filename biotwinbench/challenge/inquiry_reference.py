"""Public-input solver for inquiry-1. No generator, seed or grader access."""

from itertools import product
from math import copysign, fsum, hypot, isfinite
from random import Random

_WIDTH = 43
_FIT_TOL = 1e-8


def _design():
    # Two visits per sign octant per run with fresh continuous magnitudes.
    # Each possible switch therefore has 56 measurements on either side.
    rng = Random(903517)
    for _ in range(7):
        octants = list(product((-1, 1), repeat=3)) * 2
        rng.shuffle(octants)
        yield [[s * rng.uniform(0.05, 1.0) for s in signs] for signs in octants]


def _features(z):
    return [1.0, *z, *(v * w for i, v in enumerate(z) for w in z[i:])]


def _solve(rows):
    """Householder QR of an augmented tall system. Reject deficient rank."""
    if len(rows) < _WIDTH:
        return None
    for k in range(_WIDTH):
        # A reflection sends the current column to a signed axis without
        # squaring the condition number of the system via normal equations.
        tail = rows[k:]
        v = [row[k] for row in tail]
        norm = hypot(*v)
        if not isfinite(norm) or norm < 1e-11:
            return None
        v[0] += copysign(norm, v[0])
        scale = 2 / sum(x * x for x in v)
        for j in range(k, _WIDTH + 1):
            alpha = scale * sum(x * row[j] for x, row in zip(v, tail))
            for x, row in zip(v, tail):
                row[j] -= alpha * x
    if any(abs(row[-1]) > _FIT_TOL for row in rows[_WIDTH:]):
        return None
    coeffs = [0.0] * _WIDTH
    for i in reversed(range(_WIDTH)):
        row = rows[i]
        value = (row[-1] - fsum(row[j] * coeffs[j] for j in range(i + 1, _WIDTH))) / row[i]
        low = -2 if i < 36 else 0
        if not low - _FIT_TOL <= value <= 2 + _FIT_TOL:
            return None
        coeffs[i] = min(2.0, max(float(low), value))
    return coeffs


def _predict(model, rows):
    previous = 0.0
    for t, x in enumerate(rows):
        z = [*x, *rows[max(0, t - model["lag"])], previous]
        coeffs = model["branches"][int(x[model["gate"]] >= 0)]
        numerator = fsum(v * a for v, a in zip(_features(z), coeffs[:36], strict=True))
        denominator = 1 + fsum(v * v * d for v, d in zip(z, coeffs[36:], strict=True))
        previous = numerator / denominator
        yield previous


def fit_models(runs):
    """Return all full-rank hypotheses reproducing the supplied (X, y) pairs."""
    candidates = []
    for lag in (1, 2, 3):
        equations = []
        for rows, ys in runs:
            for t, (x, y) in enumerate(zip(rows, ys, strict=True)):
                z = [*x, *rows[max(0, t - lag)], ys[t - 1] if t else 0.0]
                # Multiply through by the denominator. For measured y, even
                # the seven unknown denominator weights enter linearly.
                equations.append((x, [*_features(z), *(-y * v * v for v in z), y]))
        for gate in range(3):
            branches = []
            for side in (False, True):
                coefficients = _solve([row[:] for x, row in equations if (x[gate] >= 0) == side])
                if coefficients is None:
                    break
                branches.append(coefficients)
            if len(branches) == 2:
                model = {"gate": gate, "lag": lag, "branches": branches}
                if all(abs(a - b) <= _FIT_TOL for rows, ys in runs
                       for a, b in zip(_predict(model, rows), ys, strict=True)):
                    candidates.append(model)
    return candidates


def _witness(model, runs):
    # Reorder only the interior of a completed run. The lab, rather than the
    # prediction, determines whether this final experiment was informative.
    best = None
    for i, (rows, ys) in enumerate(runs):
        interior = rows[1:-1]
        for offset in range(1, len(interior)):
            permuted = [rows[0], *interior[offset:], *interior[:offset], rows[-1]]
            contrast = abs(list(_predict(model, permuted))[-1] - ys[-1])
            if best is None or contrast > best[0]:
                best = contrast, i, permuted
    if best is None or best[0] < 0.02:
        raise ValueError("Could not design an informative ordering contrast")
    return best[1:]


def solve(packet, experiment):
    """Return a final action using only a public packet and experiment(X) replies."""
    if packet["track"] != "inquiry-1" or packet["budget"] < 8:
        raise ValueError("Expected an inquiry-1 packet with eight available experiments")
    runs, ids = [], []
    for rows in _design():
        reply = experiment(rows)
        runs.append((rows, reply["y"]))
        ids.append(reply["id"])
    passive = [([p["x"]] * len(p["y"]), p["y"]) for p in packet["passive"]]
    candidates = fit_models(runs + passive)
    if len(candidates) != 1:
        raise ValueError(f"Expected one identifiable model, found {len(candidates)}")
    model = candidates[0]
    i, witness = _witness(model, runs)
    reply = experiment(witness)
    contrast = abs(reply["y"][-1] - runs[i][1][-1])
    if not contrast >= 0.02:
        raise ValueError("Observed ordering contrast was too small")
    return {
        "model": model,
        "witness": [ids[i], reply["id"]],
        "explanation": (
            "Varying all input signs and magnitudes separated current and lagged effects. "
            "Only one gate and lag fit both branches and reproduced the traces recursively. "
            f"Permuting the same interior inputs changed the final signal by {contrast:.6g} "
            "with fixed endpoints. This evidence is limited to the stated synthetic family."
        ),
    }
