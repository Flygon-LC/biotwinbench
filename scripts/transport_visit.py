"""Unranked next-visit grip transfer. See spec/transport_visit.md."""

import math
import random
from pathlib import Path
from statistics import fmean, pstdev, quantiles

from biotwinbench.challenge.transfer_engine import solve

from . import extension_people, personal_simulator, visit_external

RESAMPLES = 2000
SEED = 20261223
RIDGE = 0.1


def _inputs(curve, age, first, second, gap, horizon):
    """Anchor each measurement separately. The outcome is never an input."""
    if not all(math.isfinite(x) and x > 0 for x in (age, first, second)):
        raise ValueError("Expected positive finite age and grip at both early visits")
    current = age + gap
    start, origin, end = (
        personal_simulator._at(curve, a)[0] for a in (age, current, current + horizon)
    )
    anchors = ((first + second) / 2, (first / start + second / origin) * end / 2)
    return (current, math.log(second), math.log(second / first)), anchors


def _fit(development, curve):
    """Two fixed-penalty residual fits with exactly the same design."""
    features, residuals = [], []
    for age, _, a, b, c in development:
        x, anchors = _inputs(curve, age, a[0], b[0], 4, 4)
        features.append(x)
        residuals.append([math.log(c[0] / anchor) for anchor in anchors])

    columns = list(zip(*features, strict=True))
    centers = [fmean(col) for col in columns]
    scales = [pstdev(col) or 1.0 for col in columns]

    def standardize(x):
        return [(v - m) / s for v, m, s in zip(x, centers, scales, strict=True)]

    z = list(zip(*(standardize(x) for x in features), strict=True))

    def moment(left, right):
        return fmean(x * y for x, y in zip(left, right, strict=True))

    normal = [
        [moment(left, right) + RIDGE * (i == j) for j, right in enumerate(z)]
        for i, left in enumerate(z)
    ]
    fits = [
        (fmean(y), solve(normal, [moment(col, y) for col in z]))
        for y in zip(*residuals, strict=True)
    ]

    def forecast(age, first, second):
        x, (mean, combined) = _inputs(curve, age, first, second, 0.5, 1)
        a, level, _ = standardize(x)

        # Split the fit at zero observed change. Only secular drift follows time.
        def adjust(anchor, fit):
            intercept, (w_age, w_level, w_diff) = fit
            drift = (
                intercept
                + w_age * a
                + w_level * level
                - w_diff * centers[2] / scales[2]
            )
            noise = w_diff * x[2] / scales[2]
            return anchor * math.exp((1.25 / 6) * drift + noise)

        return {
            "repeat": second,
            "mean": mean,
            "combined": combined,
            "refit": adjust(mean, fits[0]),
            "calibrated": adjust(combined, fits[1]),
        }

    return forecast


def _report(errors):
    """Resample whole people together for every method, with fitted rules fixed."""
    n = len(errors)
    squares = {key: [row[key] ** 2 for row in errors] for key in errors[0]}
    metrics = {}
    for key, values in squares.items():
        metrics[key] = {
            "rmse": round(math.sqrt(fmean(values)), 6),
            "bias": round(fmean(row[key] for row in errors), 6),
        }

    def gains(indices):
        rmse = {
            key: math.sqrt(fmean(values[i] for i in indices))
            for key, values in squares.items()
        }
        target = rmse.pop("calibrated")
        return {key: value - target for key, value in rmse.items()}

    rng = random.Random(SEED)
    estimates = gains(range(n))
    samples = [gains(rng.choices(range(n), k=n)) for _ in range(RESAMPLES)]
    intervals = {}
    for key, delta in estimates.items():
        cuts = quantiles((sample[key] for sample in samples), n=40, method="inclusive")
        intervals[key] = {
            "delta": round(delta, 6),
            "lower": round(cuts[0], 6),
            "upper": round(cuts[-1], 6),
        }
    return {
        "n": n,
        "units": "source grip units",
        "metrics": metrics,
        "gains": intervals,
        "resamples": RESAMPLES,
        "seed": SEED,
    }


def analyze(folder: Path) -> dict:
    """Return aggregates only. All participant inputs and errors remain local."""
    development = extension_people.panels(folder)["development"]
    forecast = _fit(development, personal_simulator._curve("combined"))
    errors = []
    for age, first, second, observed in visit_external.records(folder):
        predicted = forecast(age, first, second)
        errors.append({key: value - observed for key, value in predicted.items()})
    return _report(errors)
