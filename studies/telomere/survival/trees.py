"""Optional post-scoring sensitivity with nonlinear, direct horizon fits."""

import argparse
import json

import numpy as np

from .evaluate import HERE, clean, folds, resample
from .sources import load


def run(folder):
    from sklearn.ensemble import HistGradientBoostingClassifier

    train, test = load(folder)
    targets = load(folder, later=True)
    group = folds(train.unit)
    samples = [test, *targets]
    mode_indices = {
        "background": np.arange(5),
        "blood": np.arange(11),
        "chemistry": np.r_[0:5, 11:17],
        "both": np.arange(17),
        "both_ts": np.arange(18),
    }
    fits = {}
    results = {}
    for key, cols in mode_indices.items():
        x = train.x[:, cols]
        evals = [test] if key == "both_ts" else samples
        predictions = []
        for k in range(3):
            y = train.y[:, k]

            def fit(rows, y=y, x=x):
                return HistGradientBoostingClassifier(
                    max_leaf_nodes=7,
                    learning_rate=0.05,
                    l2_regularization=3.0,
                    max_iter=120,
                    min_samples_leaf=35,
                    early_stopping=False,
                    random_state=905,
                ).fit(x[rows], y[rows])

            candidates = [30, 60, 120]
            loss = np.zeros(3)
            for i in range(5):
                held = group == i
                model = fit(~held)
                for step, z in enumerate(model.staged_predict_proba(x[held]), 1):
                    if step in candidates:
                        loss[candidates.index(step)] += np.sum((z[:, 1] - y[held]) ** 2)
            selected = candidates[loss.argmin()]
            fits.setdefault(key, []).append(selected)
            model = fit(slice(None))
            b = np.vstack([s.x[:, cols] for s in evals])
            predictions.append(
                next(
                    z[:, 1]
                    for j, z in enumerate(model.staged_predict_proba(b), 1)
                    if j == selected
                )
            )
        values = np.split(
            np.column_stack(predictions), np.cumsum([len(s.x) for s in evals])[:-1]
        )
        results[key] = [
            ((z[:, :h] - s.y[:, :h]) ** 2)
            for z, s, h in zip(values, evals, [3, 2, 2, 2])
        ]
    rng = np.random.default_rng(36681)
    wt = [resample(s.unit, 2000, rng) for s in samples]

    def diff(k, j, ids):
        delta = [(results[j][i] - results[k][i]).mean(1) for i in ids]
        reps = [wt[i] @ e / wt[i].sum(1) for e, i in zip(delta, ids)]
        return {
            "gain": np.mean([v.mean() for v in delta]),
            "interval": np.quantile(np.mean(reps, axis=0), [0.025, 0.975]).tolist(),
        }

    return {
        "iterations": fits,
        "errors": {k: [v.mean(0).tolist() for v in z] for k, z in results.items()},
        "early": diff("both_ts", "both", [0]),
        "later": {
            j: diff("both", j, [1, 2, 3]) for j in ("blood", "chemistry", "background")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    s = json.dumps(clean(run(a.folder)), indent=2, allow_nan=False) + "\n"
    if a.check:
        if (HERE / "trees.json").read_text() != s:
            raise SystemExit("Tree mismatch")
        print("Tree controls matched.")
    else:
        print(s, end="")
