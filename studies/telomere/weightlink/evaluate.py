"""Replay the two six-month forecasting comparisons. Export aggregate scores only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_weightlink import MODELS, Task

from . import sources

HERE = Path(__file__).resolve().parent
PLAN = "288c2954d51027adf7d2749dd649af382bc21af798a1f087cfa5102e682071df"
DRAWS = 10_000
COMPARISONS = (
    ("linked", "linear"),
    ("linked", "quadratic"),
    ("quadratic_linked", "quadratic"),
)


def resamples(group, cluster):
    """A draw repeats all rows of a sampled cluster in their original stratum."""
    rng = np.random.default_rng(6732)
    labels, first, index = np.unique(cluster, return_index=True, return_inverse=True)
    index = index.ravel()
    if not np.array_equal(group[first][index], group):
        raise ValueError("Cluster spans groups")
    weights = np.empty((DRAWS, len(labels)), dtype=int)
    for g in np.unique(group):
        units = np.flatnonzero(group[first] == g)
        n = len(units)
        weights[:, units] = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    return weights[:, index]


def score(error, group, cluster):
    """Average losses over partitions first, retaining one paired loss per row."""
    squared = np.mean(error**2, axis=0)
    absolute = np.mean(np.abs(error), axis=0)
    mse, mae = squared.mean(axis=0), absolute.mean(axis=0)
    sampled = resamples(group, cluster) @ squared
    stats = {
        name: {"rmse": float(np.sqrt(mse[i])), "mae": float(mae[i])}
        for i, name in enumerate(MODELS)
    }
    pairs = {}
    for extra, base in COMPARISONS:
        i, j = MODELS.index(extra), MODELS.index(base)
        if np.any(sampled[:, j] <= 0):
            raise ValueError("Zero control loss, percent gain undefined")
        gains = 100 * (1 - sampled[:, i] / sampled[:, j])
        lower, upper = np.percentile(gains, [2.5, 97.5])
        pairs[f"{extra}_vs_{base}"] = {
            "gain": float(100 * (1 - mse[i] / mse[j])),
            "interval": [float(lower), float(upper)],
            "passes": bool(mse[i] < mse[j] and mae[i] < mae[j] and lower > 0),
        }
    return {
        "rows": len(group),
        "clusters": len(np.unique(cluster)),
        "errors": stats,
        "comparisons": pairs,
    }


def evaluate(task):
    within = score(task.errors(), task.group, task.cluster)
    held = task.errors(holdout=True)
    by_group = {}
    for group in np.unique(task.group):
        mask = task.group == group
        by_group[str(group)] = score(
            held[:, mask], task.group[mask], task.cluster[mask]
        )
    checks = ("linked_vs_linear", "linked_vs_quadratic")
    return {
        "within": within,
        "holdout_pooled": score(held, task.group, task.cluster),
        "holdout_by_group": by_group,
        "passes": all(within["comparisons"][c]["passes"] for c in checks),
        "consistent_holdout_direction": all(
            r["comparisons"][c]["gain"] > 0 for r in by_group.values() for c in checks
        ),
    }


def build(cache, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    data = sources.load(cache, download)
    results = {"plan": PLAN, "workbook": sources.SHA256, "qc": sources.qc(data)}
    primary = {key: x[~data["ambiguous"]] for key, x in data.items()}
    for name, rows in (("primary", primary), ("all", data)):
        results[name] = {
            target: evaluate(Task.make(rows, target)) for target in ("weight", "assay")
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = build(args.cache, args.download)
    if args.check:
        expected = json.loads((HERE / "results.json").read_text())
        verify(results, expected)
        print("All aggregate scores reproduced.")
    else:
        print(json.dumps(results, indent=2, allow_nan=False))


def verify(actual, expected, key="results"):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Keys differ in {key}")
        for name, x in expected.items():
            verify(actual[name], x, f"{key}.{name}")
    elif isinstance(expected, (float, list)):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8, err_msg=key)
    elif actual != expected:
        raise ValueError(f"Different value in {key}")


if __name__ == "__main__":
    main()
