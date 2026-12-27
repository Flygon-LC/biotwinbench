"""Reconstruct linear transfer forecasts from the two source tables using an SVD."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import sources

PENALTIES = np.array([0.01, 0.1, 1.0, 10.0, 100.0])


def _rows(paths, target, other):
    eligible = [(donor, path) for donor, path in paths if len(path) >= 3]
    counts = Counter(donor for donor, _ in eligible)
    features, outcomes, donors, weights, first = [], [], [], [], []
    for donor, path in eligible:
        series_weight = 1 / (len(counts) * counts[donor])
        for i, (a, b, c) in enumerate(zip(path, path[1:], path[2:])):
            gap, horizon = b[0] - a[0], c[0] - b[0]
            if min(gap, horizon) <= 0:
                raise ValueError("Expected increasing observation dates")
            prior = b - a
            total = b - path[0]
            # Only assay changes use the capped ratio. Growth uses the full gap.
            ratio = min(3.0, horizon / gap)
            rate = prior[1] / gap
            features.append(
                [
                    horizon,
                    gap,
                    math.log(horizon),
                    math.log(gap),
                    total[0],
                    math.log1p(total[0]),
                    prior[target],
                    total[target],
                    prior[target] * ratio,
                    prior[1],
                    rate,
                    rate * horizon,
                    total[1],
                    prior[other],
                    total[other],
                    prior[other] * ratio,
                ]
            )
            outcomes.append(c[target] - b[target])
            donors.append(donor)
            weights.append(series_weight / (len(path) - 2))
            first.append(series_weight if i == 0 else 0.0)
    return tuple(map(np.asarray, (features, outcomes, donors, weights, first)))


def _grid(train, y, weights, test):
    """Predict at all five penalties from one weighted singular value decomposition."""
    mean = np.average(train, axis=0, weights=weights)
    scale = np.sqrt(np.average((train - mean) ** 2, axis=0, weights=weights))
    scale[scale < 1e-10] = np.inf
    # Center the response for a free intercept and normalize each fold to unit mass.
    intercept = np.average(y, weights=weights)
    root = np.sqrt(weights / weights.sum())
    design = (train - mean) / scale * root[:, None]
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    response = u.T @ (root * (y - intercept))
    factors = (s * response)[:, None] / (s[:, None] ** 2 + PENALTIES)
    return intercept + ((test - mean) / scale @ vt.T) @ factors


def _forecast(x, y, donors, weights, test):
    losses = []
    for donor in np.unique(donors):
        fit = donors != donor
        held_out = _grid(x[fit], y[fit], weights[fit], x[~fit])
        losses.append(
            np.average((held_out - y[~fit, None]) ** 2, axis=0, weights=weights[~fit])
        )
    best = np.argmin(np.mean(losses, axis=0))
    return PENALTIES[best], _grid(x, y, weights, test)[:, best]


def check(folder, results):
    """Verify the archived transfer scores and penalties for both assay roles."""
    root = sources.cache(folder)
    labs = {"sturm": sources.sturm(root), "salpea": sources.salpea(root)[0]}
    models = {
        "history": slice(9),
        "growth": slice(13),
        "assay": np.r_[0:9, 13:16],
        "linked": slice(None),
    }

    def verify(key, value, expected):
        if not math.isclose(value, expected, rel_tol=1e-11, abs_tol=1e-13):
            raise ValueError(f"{key} differs: computed {value}, archived {expected}")

    for target, column, other in (("telomere", 2, 3), ("mitochondrial", 3, 2)):
        rows = {k: _rows(paths, column, other) for k, paths in labs.items()}
        for source, destination in (("sturm", "salpea"), ("salpea", "sturm")):
            x, y, donors, w, _ = rows[source]
            z, actual, groups, weights, first = rows[destination]
            saved = results[target][destination]
            label = f"{target}.{destination}"
            unique = np.unique(groups)
            verify(f"{label}.donors", len(unique), saved["donors"])
            verify(f"{label}.series", np.count_nonzero(first), saved["series"])
            verify(f"{label}.forecasts", len(z), saved["forecasts"])
            for donor in unique:
                for mass in (weights, first):
                    verify(
                        f"{label}.weight", mass[groups == donor].sum(), 1 / len(unique)
                    )

            predictions = {"zero": np.zeros_like(actual), "average": -z[:, 6] / 2}
            for name, cols in models.items():
                penalty, pred = _forecast(x[:, cols], y, donors, w, z[:, cols])
                verify(f"{label}.penalties.{name}", penalty, saved["penalties"][name])
                predictions[name] = pred
            for name, pred in predictions.items():
                error = pred - actual
                for subset, mass in (("scores", weights), ("first", first)):
                    for metric, values in (("mse", error**2), ("mae", abs(error))):
                        verify(
                            f"{label}.{subset}.{name}.{metric}",
                            np.average(values, weights=mass),
                            saved[subset][name][metric],
                        )
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(
        parser.parse_args().folder,
        json.loads(Path(__file__).with_name("results.json").read_text()),
    )
    print("Linear transfer checks passed for both assays in both directions.")
