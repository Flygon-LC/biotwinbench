"""Public experiment design and reference recovery for inquiry-2."""

from itertools import product
from math import fsum
from random import Random

from .inquiry_reference import _features, _solve

_GRID = 4096
_LIMIT = 2047
_LAGS = (1, 2, 3)
_EPS = 1e-8


def _balanced_rows(rng):
    # Every gate and every admissible cut gives an 8:8 split.
    signs = list(product((-1, 1), repeat=3)) * 2
    rng.shuffle(signs)
    return [[s * rng.uniform(0.51, 1.0) for s in triple] for triple in signs]


def _state(rows, t, lags, previous):
    delayed = [rows[max(0, t - lag)][j] for j, lag in enumerate(lags)]
    return [*rows[t], *delayed, previous]


def _response(coeffs, z):
    numerator = fsum(a * v for a, v in zip(coeffs[:36], _features(z), strict=True))
    return numerator / (1 + fsum(d * v * v for d, v in zip(coeffs[36:], z, strict=True)))


def _predict(model, rows):
    y = 0.0
    for t, x in enumerate(rows):
        high = x[model["gate"]] >= model["cut"] / _GRID
        y = _response(model["branches"][high], _state(rows, t, model["lags"], y))
        yield y


def _matches(model, runs):
    return all(abs(a - b) <= _EPS for x, y in runs for a, b in zip(_predict(model, x), y, strict=True))


def fit_models(runs):
    """Fit all full-rank gate and delay combinations on the outer-band experiments."""
    candidates = []
    for lags in product(_LAGS, repeat=3):
        equations = []
        for rows, ys in runs:
            for t, (x, y) in enumerate(zip(rows, ys, strict=True)):
                z = _state(rows, t, lags, ys[t - 1] if t else 0.0)
                equations.append((x, [*_features(z), *(-y * v * v for v in z), y]))
        for gate in range(3):
            branches = []
            for side in (False, True):
                coeffs = _solve([r[:] for x, r in equations if (x[gate] > 0) == side])
                if coeffs is None:
                    break
                branches.append(coeffs)
            if len(branches) == 2:
                # Cut 0 stands in for any legal cut on the outer band only.
                model = {"gate": gate, "lags": list(lags), "cut": 0, "branches": branches}
                if _matches(model, runs):
                    candidates.append(model)
    return candidates


def _find_cut(model, rng, experiment, runs):
    lo, hi = -_LIMIT, _LIMIT
    for _ in range(3):
        # Each ordered trial divides the inclusive integer interval into 17
        # bins, resolving up to 17**3 = 4913 possible cuts in three runs.
        n = hi - lo + 1
        probes = [lo + i * n // 17 - 1 for i in range(1, 17)]
        rows = _balanced_rows(rng)
        for x, k in zip(rows, probes, strict=True):
            x[model["gate"]] = k / _GRID
        ys = experiment(rows)["y"]
        runs.append((rows, ys))
        for t, (k, y) in enumerate(zip(probes, ys, strict=True)):
            # The observed previous output keeps each comparison independent
            # of which branches were used earlier in the same experiment.
            z = _state(rows, t, model["lags"], ys[t - 1] if t else 0.0)
            low, high = (abs(_response(a, z) - y) <= _EPS for a in model["branches"])
            if not low and not high:
                raise ValueError("Neither fitted branch reproduced a threshold probe")
            if not low:
                hi = min(hi, k)
            if not high:
                lo = max(lo, k + 1)
    # Both bounds are attained probes. Unless the corresponding neighbor
    # is outside the domain, lo has a low observation at (lo-1)/4096 and
    # hi has a high observation at hi/4096. Equality proves the bracket.
    if lo != hi:
        raise ValueError("Threshold is ambiguous or inconsistent")
    return lo


def _alternatives(model):
    for i, lag in enumerate(model["lags"]):
        for other in _LAGS:
            if other != lag:
                lags = model["lags"].copy()
                lags[i] = other
                yield {**model, "lags": lags}
    for cut in (model["cut"] - 1, model["cut"] + 1):
        if abs(cut) <= _LIMIT:
            yield {**model, "cut": cut}


def _final(model, rows):
    return list(_predict(model, rows))[-1]


def _tests(model, rng):
    alternatives = list(_alternatives(model))
    for _ in range(1000):
        a = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(16)]
        interior = a[1:-1]
        rng.shuffle(interior)
        a[-1][model["gate"]] = (model["cut"] - 1) / _GRID
        b = [a[0], *interior, a[-1]]
        c = [*a[:-1], a[-1].copy()]
        c[-1][model["gate"]] = model["cut"] / _GRID
        tests = [a, b, c]
        forecast = [_final(model, rows) for rows in tests]
        if min(abs(forecast[0] - y) for y in forecast[1:]) < 0.02 + _EPS:
            continue
        if all(any(abs(_final(other, rows) - y) >= 0.02 + _EPS
                   for rows, y in zip(tests, forecast, strict=True)) for other in alternatives):
            return tests, forecast
    raise ValueError("Failed to design distinguishing tests within the search budget")


def solve(packet, experiment):
    """Return the final submission using the public packet and nine run replies."""
    if packet["track"] != "inquiry-2" or packet["budget"] < 9:
        raise ValueError("Expected an inquiry-2 packet with nine available experiments")
    rng = Random(772391)
    runs = []
    for _ in range(6):
        rows = _balanced_rows(rng)
        runs.append((rows, experiment(rows)["y"]))
    candidates = fit_models(runs)
    if len(candidates) != 1:
        raise ValueError(f"Expected one identifiable structure, found {len(candidates)}")
    model = candidates[0]
    model["cut"] = _find_cut(model, rng, experiment, runs)
    passive = [([p["x"]] * len(p["y"]), p["y"]) for p in packet["passive"]]
    if not _matches(model, runs + passive):
        raise ValueError("Recovered model does not reproduce the discovery runs")
    tests, forecast = _tests(model, rng)
    return {"model": model, "tests": tests, "forecast": forecast}
