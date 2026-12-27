"""Check the archived Sturm to Endicott forecasts by augmented least squares."""

import argparse
import json
import math
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from . import sources

HERE = Path(__file__).resolve().parent
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)


def _rows(paths):
    """Rebuild features and changes from the two readings and each later date."""
    counts = Counter(line for line, _ in paths)
    x, y, groups, weights, first = [], [], [], [], []
    for line, series in paths:
        day, divisions, assay = series[1, :3]
        interval, growth, change = series[1, :3] - series[0, :3]
        speed = min(2.0, max(0.0, growth / interval))
        for i, visit in enumerate(series[2:]):
            horizon = visit[0] - day
            x.append(
                [horizon, speed, divisions, horizon * speed, interval, assay, change]
            )
            y.append(visit[1:3] - series[1, 1:3])
            groups.append(line)
            # Each donor has unit mass. For the early score each series has one visit.
            weights.append(1 / (counts[line] * (len(series) - 2)))
            first.append(1 / counts[line] if i == 0 else 0.0)
    return tuple(map(np.asarray, (x, y, groups, weights, first)))


def _standardize(train, test, w):
    mean = np.average(train, axis=0, weights=w)
    sd = np.sqrt(np.average((train - mean) ** 2, axis=0, weights=w))
    scale = np.where(sd > 1e-10, sd, np.inf)
    return (train - mean) / scale, (test - mean) / scale


def _expand(x):
    products = [a * b for a, b in combinations_with_replacement(x.T, 2)]
    return np.column_stack([x, *products])


def _grid(x, y, w, test, quadratic):
    x, test = _standardize(x, test, w)
    if quadratic:
        x, test = _standardize(_expand(x), _expand(test), w)

    # Explicit intercept with no penalty. Scale data rows for a mean-loss objective.
    n, p = x.shape
    root = np.sqrt(w / w.sum())
    design = np.column_stack([np.ones(n), x]) * root[:, None]
    target = np.r_[root * y, np.zeros(p)]
    penalty = np.column_stack([np.zeros(p), np.eye(p)])
    forecasts = []
    for strength in PENALTIES:
        system = np.vstack([design, math.sqrt(strength) * penalty])
        coef = np.linalg.lstsq(system, target, rcond=None)[0]
        forecasts.append(coef[0] + test @ coef[1:])
    return np.column_stack(forecasts)


def _tune(x, y, groups, w, test, quadratic=False):
    errors = []
    for line in np.unique(groups):
        fit = groups != line
        pred = _grid(x[fit], y[fit], w[fit], x[~fit], quadratic)
        errors.append(np.average((pred - y[~fit, None]) ** 2, axis=0, weights=w[~fit]))
    best = np.argmin(np.mean(errors, axis=0))
    return _grid(x, y, w, test, quadratic)[:, best], PENALTIES[best]


def _local(x, y, groups, w):
    pred = np.empty_like(y)
    for line in np.unique(groups):
        fit = groups != line
        pred[~fit], _ = _tune(x[fit], y[fit], groups[fit], w[fit], x[~fit])
    return pred


def _slope(x, y, w):
    root = np.sqrt(w)
    return np.linalg.lstsq((x * root)[:, None], y * root, rcond=None)[0].item()


def validate(root) -> tuple[int, float]:
    """Return the number of verified scalars and the largest absolute difference."""
    (src, dst, _, _), _ = sources.joined(sources.cache(root))
    train, outcomes, lines, w, _ = _rows(src)
    test, actual, groups, weights, first = _rows(dst)
    results = json.loads((HERE / "results.json").read_text())
    shape = json.loads((HERE / "shape.json").read_text())
    differences = []

    def check(label, value, saved):
        if not math.isclose(value, saved, rel_tol=1e-11, abs_tol=1e-13):
            raise ValueError(f"Direct check failed for {label}: {value} vs {saved}")
        differences.append(abs(float(value) - saved))

    def score(label, errors, wt, saved):
        check(label + ".mse", np.average(errors**2, weights=wt), saved["mse"])
        check(label + ".mae", np.average(abs(errors), weights=wt), saved["mae"])

    scale = _slope(train[:, 3], outcomes[:, 0], w)
    rate = min(0.0, _slope(outcomes[:, 0], outcomes[:, 1], w))
    full = test[:, 3]
    reserve = np.maximum(5.0, 60.0 - test[:, 2])
    saturated = reserve * (1.0 - np.exp(-full / reserve))
    local_growth = _local(test[:, :5], actual[:, 0], groups, weights)
    for j, name in enumerate(("divisions", "methylation")):
        width = 7 if j else 5
        x, z = train[:, :width], test[:, :width]
        y = outcomes[:, j]
        factor = rate if j else 1.0
        daily = _slope(x[:, 0], y, w)
        params = {"scale": scale, "daily_rate": daily, "molecular_rate": factor}
        pred = {
            "zero": np.zeros(len(test)),
            "days": daily * z[:, 0],
            "linear": factor * full,
            "proportional": factor * scale * full,
            "saturating": factor * saturated,
            "local": _local(z, actual[:, j], groups, weights) if j else local_growth,
        }
        for model in ("ridge", "quadratic"):
            pred[model], params[model] = _tune(x, y, lines, w, z, model == "quadratic")
        if j:
            # Measured future growth is used only in the archived diagnostic.
            pred["observed"] = rate * actual[:, 0]
        saved = results[name]
        for key, value in params.items():
            check(f"{name}.params.{key}", value, saved["params"][key])
        for model, forecast in pred.items():
            for subset, wt in (("scores", weights), ("first", first)):
                score(
                    f"{name}.{subset}.{model}",
                    forecast - actual[:, j],
                    wt,
                    saved[subset][model],
                )

    score(
        "methylation.local_growth",
        rate * local_growth - actual[:, 1],
        weights,
        shape["methylation"]["local_growth"],
    )
    return len(differences), max(differences)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    count, maximum = validate(cli.parse_args().root)
    print(f"{count} checks passed, maximum absolute discrepancy {maximum:.6g}")
