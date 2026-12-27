"""Calculate aggregate results without exporting measurements or individual predictions."""

import numpy as np

from biotwinbench.simulators.telomere_holdout import (
    forecasts,
    metrics,
    nested,
    profile,
    spot_weights,
)

from .source import load


def interval(y, p, q, indices):
    def errors(a):
        return np.sqrt(np.mean((a - y)[indices] ** 2, axis=1))

    return np.quantile(errors(p) - errors(q), [0.025, 0.975]).tolist()


def audit(spots, y, test):
    n = len(y)
    rng = np.random.default_rng(391)
    labels = np.array([rng.permutation(y) for _ in range(10000)])
    out = {}
    for rounded in [False, True]:
        for grouped in [False, True]:
            w, hits = spot_weights(spots, test, grouped, rounded)
            pred = labels @ w.T
            scores = 1 - ((pred - labels) ** 2).sum(1) / ((y - y.mean()) ** 2).sum()
            # For every nonconstant label vector, W preserves constants.
            # The largest singular value bounds error on the centered vector.
            centered = np.eye(n) - np.ones((n, n)) / n
            floor = 1 - np.linalg.norm((w - np.eye(n)) @ centered, ord=2) ** 2
            key = ("rounded" if rounded else "exact") + ("_new" if grouped else "_seen")
            out[key] = {
                "hit_rate": hits,
                "actual": metrics(y, w @ y),
                "all_labels_floor": floor,
                "random_quantiles": np.quantile(scores, [0.025, 0.5, 0.975]).tolist(),
            }
    return out


def evaluate(root):
    s, y, t, seen, panels = load(root)
    n = len(y)
    boot = np.random.default_rng(392).integers(n, size=(10000, n))
    rest, challenge = profile(s[:, 0]), profile(s[:, 1])
    predicted = forecasts(rest, challenge, y)
    archive = {}
    for k, (matrix, missing) in enumerate(panels, 1):
        p = (matrix * missing).sum(0) / missing.sum(0)
        r2 = [metrics(y, row)["r2"] for row in matrix]
        archive[str(k)] = {
            "panels": len(matrix),
            "mixed_mean": np.mean(r2),
            "mixed_range": [min(r2), max(r2)],
            "omitted": metrics(y, p),
            "vs_mean": interval(y, p, predicted["mean"], boot),
        }
    fits = {key: metrics(y, p) for key, p in predicted.items()}
    deleted = []
    for i in range(n):
        keep = np.arange(n) != i
        f = forecasts(rest[keep], challenge[keep], y[keep])
        deleted.append({key: metrics(y[keep], p)["rmse"] for key, p in f.items()})
    comparisons = {}
    for key, p in predicted.items():
        if key == "paired":
            continue
        impacts = [d["paired"] - d[key] for d in deleted]
        comparisons[key] = {
            "delta": fits["paired"]["rmse"] - fits[key]["rmse"],
            "interval": interval(y, predicted["paired"], p, boot),
            "delete_one_range": [min(impacts), max(impacts)],
        }
    rng = np.random.default_rng(393)
    null = []
    while len(null) < 499:
        idx = rng.permutation(n)
        if np.any(idx == np.arange(n)):
            continue
        null.append(
            metrics(y, nested(np.column_stack([rest, challenge[idx] - rest]), y))[
                "rmse"
            ]
        )
    return {
        "people": n,
        "early_spots": s.size,
        "distinct": len(np.unique(s)),
        "unique_to_one": sum(len(np.unique(row)) for row in s) == len(np.unique(s)),
        "archived_spot": metrics(y, seen),
        "omissions": archive,
        "lookup": audit(s, y, t),
        "profiles": fits,
        "paired_minus_control": comparisons,
        "mispaired": {
            "n": len(null),
            "as_good_or_better": int(np.sum(np.array(null) <= fits["paired"]["rmse"])),
            "quantiles": np.quantile(null, [0.025, 0.5, 0.975]).tolist(),
        },
    }


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(evaluate(sys.argv[1]), indent=2))
