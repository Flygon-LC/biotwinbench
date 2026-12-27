"""Rebuild aggregate forecasts with no participant or donor-level output."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_reserve as model

from .checks import run
from .sources import FILES, panels

HERE = Path(__file__).resolve().parent
PLAN = "d1774a333b638cd1d39e8342e66f248eab420e730239ce70c2a4852164f72067"
CONTROLS = ("capacity", "rescaled", "linear", "quadratic")


def mismatch(data, mask, reference, params):
    """Expected error after substituting another donor's early signal."""
    _, z = model.scale(reference.x[:, -1], data.x[:, -1], reference.w)
    _, first = np.unique(data.series, return_index=True)
    donors = data.donor[first]
    alternatives = data.donor[mask, None] != donors
    n_series = (donors == donors[:, None]).sum(1)
    weights = alternatives / n_series
    weights /= weights.sum(1, keepdims=True)
    p = model.capacity(data.x[mask, 2, None], z[first], params)
    delta = p - data.y[mask, None]
    return np.sum(weights * delta**2, axis=1), np.sum(weights * abs(delta), axis=1)


def forecasts(target, source=None, curves_only=False):
    predictions = {}
    coefficients = []
    alternate = np.zeros_like(target.y)
    absolute = alternate.copy()
    splits = (
        target.folds()
        if source is None
        else [(source, target, np.ones(len(target.y), bool))]
    )
    for train, test, mask in splits:
        estimates, params = model.predict(
            train, test.x, None if source is None else test.w, curves_only
        )
        coefficients.append(float(params[0]))
        for key, vector in estimates.items():
            if key not in predictions:
                predictions[key] = np.full_like(target.y, np.nan)
            predictions[key][mask] = vector
        if not curves_only:
            alternate[mask], absolute[mask] = mismatch(
                target, mask, train if source is None else test, params
            )
    losses = {
        key: ((pred - target.y) ** 2, abs(pred - target.y))
        for key, pred in predictions.items()
    }
    if not curves_only:
        losses["substitute"] = (alternate, absolute)
    return losses, coefficients


def by_donor(data, err, position="all"):
    w = data.w
    if position != "all":
        start, n = np.unique(data.series, return_index=True, return_counts=True)[1:]
        w = np.zeros_like(data.w)
        indices = start if position == "first" else start + n - 1
        w[indices] = n * data.w[indices]
    group = np.unique(data.donor, return_inverse=True)[1]
    return np.bincount(group, w * err) / np.bincount(group, w)


def gain(value, reference):
    return 100 * (1 - value / reference)


def omission(target, source=None):
    scores = []
    for _, _, mask in target.folds():
        reduced = target.select(~mask)
        e, _ = forecasts(reduced, source, curves_only=True)
        scores.append(gain(reduced.w @ e["reserve"][0], reduced.w @ e["capacity"][0]))
    output = {"target": [min(scores), max(scores)]}
    if source is not None:
        scores = []
        for reduced, _, _ in source.folds():
            e, _ = forecasts(target, reduced, curves_only=True)
            scores.append(gain(target.w @ e["reserve"][0], target.w @ e["capacity"][0]))
        output["source"] = [min(scores), max(scores)]
    return output


def evaluate(target, source=None):
    errors, b = forecasts(target, source)
    n = len(np.unique(target.donor))
    draws = np.random.default_rng(8531).multinomial(n, np.full(n, 1 / n), size=10000)
    scores = {}
    for pos in ("all", "first", "last"):
        scores[pos] = {
            name: {
                "mse": by_donor(target, squared, pos).mean(),
                "mae": by_donor(target, absolute, pos).mean(),
            }
            for name, (squared, absolute) in errors.items()
        }

    def compare(candidate, control):
        new = by_donor(target, errors[candidate][0])
        base = by_donor(target, errors[control][0])
        interval = np.quantile(gain(draws @ new, draws @ base), [0.025, 0.975])
        a, r = scores["all"][candidate], scores["all"][control]
        return {
            "mse_gain_pct": gain(new.mean(), base.mean()),
            "interval_pct": interval.tolist(),
            "mae_gain_pct": gain(a["mae"], r["mae"]),
            "donors_improved": int((new < base).sum()),
            "donors_tied": int((new == base).sum()),
        }

    comparisons = {name: compare("reserve", name) for name in (*CONTROLS, "substitute")}
    drops = omission(target, source)
    passed = (
        all(
            comparisons[key]["interval_pct"][0] > 0
            and comparisons[key]["mse_gain_pct"] > 0
            and comparisons[key]["mae_gain_pct"] > 0
            for key in CONTROLS
        )
        and comparisons["substitute"]["mse_gain_pct"] > 0
        and all(vals[0] > 0 for vals in drops.values())
    )
    return {
        "scores": scores,
        "reserve_vs": comparisons,
        "ridge_additions": {
            key: compare(key + "_tl", key) for key in ("linear", "quadratic")
        },
        "nonzero_b_fits": sum(v > 0 for v in b),
        "fits": len(b),
        "refit_omission_gain_pct": drops,
        "passes": passed,
    }


def build(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Study plan changed")
    data = panels(folder, download)
    tests = {}
    for name, target in data.items():
        other = next(k for k in data if k != name)
        tests[name] = evaluate(target)
        tests[other + "_to_" + name] = evaluate(target, data[other])
    return {
        "plan": PLAN,
        "sources": {k: v[1] for k, v in FILES.items()},
        "coverage": {
            name: {
                "donors": len(np.unique(d.donor)),
                "series": len(np.unique(d.series)),
                "forecasts": len(d.y),
                "negative_growth": int((d.y < 0).sum()),
            }
            for name, d in data.items()
        },
        "tests": tests,
        "exploratory": run(data, folder),
        "passes": all(t["passes"] for t in tests.values()),
    }


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        return round(float(obj), 7)
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(build(args.cache, args.download))
    if args.check:
        if result != json.loads((HERE / "results.json").read_text()):
            raise SystemExit("Reserve study results changed")
        print("All four reserve comparisons reproduced.")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
