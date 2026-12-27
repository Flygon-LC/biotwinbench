"""Block-held-out forecasts and comparisons for WASH Benefits Bangladesh."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_followup import ChangeModel, partition

from .wash import SHA, load

HERE = Path(__file__).resolve().parent
TARGETS = ("telomere", "length", "weight", "head")
METHODS = (
    "repeat",
    "mean",
    "local",
    "maternal",
    "growth",
    "all",
    "maternal2",
    "growth2",
    "all2",
)


def design(t, name):
    if name.rstrip("2") == "local":
        return [*range(5), 7 + t]
    if name.rstrip("2") == "maternal":
        return [*range(7), 7 + t]
    if name.rstrip("2") == "growth":
        return [*range(7), 8, 9, 10]
    if name.rstrip("2") == "all":
        return list(range(11))
    raise ValueError(name)


def replacements(model, x, y, clusters, replace):
    """Average error over all other sources in the person's test cluster."""
    result = np.full(len(x), np.nan)
    for g in np.unique(clusters):
        members = np.flatnonzero(clusters == g)
        if len(members) < 2:
            continue
        left, right = np.nonzero(~np.eye(len(members), dtype=bool))
        z = x[members[left]].copy()
        z[:, replace] = x[members[right]][:, replace]
        result[members] = np.mean(
            ((model.predict(z) - y[members[left]]) ** 2).reshape(len(members), -1),
            axis=1,
        )
    return result


def predict(visits):
    y = visits.change
    x = visits.baseline
    folds = partition(visits.blocks)
    pred = {n: np.full_like(y, np.nan) for n in METHODS}
    swapped = {n: np.full_like(y, np.nan) for n in ("all", "all2")}
    for f in range(5):
        va = folds == f
        pred["repeat"][va] = 0
        pred["mean"][va] = y[~va].mean(axis=0)
        for t in range(4):
            for n in METHODS[2:]:
                if t == 0 and n.startswith("growth"):
                    continue
                cols = design(t, n)
                m = ChangeModel.fit(
                    x[~va][:, cols],
                    y[~va, t],
                    visits.blocks[~va],
                    nonlinear=n.endswith("2"),
                )
                pred[n][va, t] = m.predict(x[va][:, cols])
                if n in swapped:
                    swapped[n][va, t] = replacements(
                        m,
                        x[va],
                        y[va, t],
                        visits.clusters[va],
                        [7] if t else [8, 9, 10],
                    )
    return pred, swapped, folds


def weights(blocks):
    labels, index = np.unique(blocks, return_inverse=True)
    n = len(labels)
    return index.ravel(), np.random.default_rng(14021).multinomial(
        n, np.full(n, 1 / n), size=5000
    )


def gain(a, b):
    return 100 * np.mean(1 - b / a, axis=-1)


def paired(a, b, idx, w, folds, arm):
    def by_block(x):
        z = np.zeros((w.shape[1], x.shape[1]))
        np.add.at(z, idx, x)
        return z

    s, t = by_block(a), by_block(b)
    boot = gain(w @ s, w @ t)
    omit = gain(s.sum(0) - s, t.sum(0) - t)

    def subset(keep):
        return float(gain(a[keep].sum(0), b[keep].sum(0)))

    return {
        "gain": float(gain(s.sum(0), t.sum(0))),
        "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "folds": [subset(folds == j) for j in range(5)],
        "arms": [subset(arm == j) for j in range(2)],
        "omit_block": [float(omit.min()), float(omit.max())],
    }


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float):
        return round(x, 7)
    return x


def report(visits):
    pred, swapped, folds = predict(visits)
    idx, w = weights(visits.blocks)
    arm = visits.baseline[:, 4]
    errors = {n: p - visits.change for n, p in pred.items()}
    metrics = {}
    for j, k in enumerate(TARGETS):
        metrics[k] = {}
        for n, e in errors.items():
            if not j and n.startswith("growth"):
                continue
            if not np.isfinite(e[:, j]).all():
                raise ValueError("missing prediction")
            metrics[k][n] = {
                "rmse": float(np.sqrt(np.mean(e[:, j] ** 2))),
                "mae": float(np.mean(np.abs(e[:, j]))),
            }
    tests = {}
    for key, cols, ref, new in [
        ("growth_to_telo", [0], "maternal", "all"),
        ("telo_to_growth", [1, 2, 3], "growth", "all"),
        ("between_growth", [1, 2, 3], "maternal", "growth"),
    ]:
        test = {}
        passed = True
        for family, suffix in [("linear", ""), ("quadratic", "2")]:
            a = errors[ref + suffix][:, cols] ** 2
            b = errors[new + suffix][:, cols] ** 2
            r = paired(a, b, idx, w, folds, arm)
            passed = passed and r["gain"] >= 2 and r["ci"][0] > 0 and min(r["arms"]) > 0
            r["per_channel"] = {
                TARGETS[t]: paired(a[:, [j]], b[:, [j]], idx, w, folds, arm)
                for j, t in enumerate(cols)
            }
            if new == "all":
                bad = swapped[new + suffix][:, cols]
                use = np.isfinite(bad).all(axis=1)
                r["swap_n"] = int(use.sum())
                r["gain_against_swap"] = float(gain(bad[use].sum(0), b[use].sum(0)))
                passed = passed and r["gain_against_swap"] > 0
            test[family] = r
        if new == "all":
            test["passed"] = passed
        tests[key] = test
    return clean(
        {
            "plan": hashlib.sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
            "source": SHA,
            "people": len(idx),
            "clusters": len(set(visits.clusters)),
            "blocks": w.shape[1],
            "repeats_removed": visits.repeated,
            "min_gap_days": visits.gap,
            "models": metrics,
            "tests": tests,
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    r = report(load(args.directory, args.download))
    if args.check:
        if r != json.loads((HERE / "results.json").read_text()):
            raise SystemExit("archive mismatch")
        print("WASH baseline-only replay matches.")
    else:
        print(json.dumps(r, indent=2, allow_nan=False))
