"""Test a bulk mixture and flexible comparisons after seeing the main results."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from biotwinbench.simulators.telomere_contrast import features, mixture, weights

from .novel import average, intervals, losses, predictors, split
from .ordering import HERE, N, write
from .sources import load


def compare(loss):
    return {
        a + "_vs_" + b: 100 * (1 - loss[a] / loss[b])
        for a, b in [
            ("expanded", "mixture"),
            ("expanded", "matched"),
            ("expanded", "tree_pair"),
            ("expanded", "age_pair"),
            ("expanded", "context"),
            ("mixture", "context"),
            ("mixture", "age_pair"),
            ("mixture", "matched"),
            ("mixture", "tree_pair"),
            ("tree_pair", "tree"),
            ("tree_pair", "age_pair"),
        ]
    }


def fit(d, train):
    w = weights(train, len(d["host"]))
    p = predictors(d, w, small=True)
    a = features(d, w)
    ix = w > 0
    ind = d["hist"][:, None] == np.unique(d["hist"][ix])
    for key, model in [("tree", "context"), ("tree_pair", "matched")]:
        x = np.column_stack([ind, a[model]])
        fit = ExtraTreesRegressor(
            n_estimators=240, min_samples_leaf=8, random_state=137, n_jobs=1
        )
        fit.fit(x[ix], d["tumor"][ix], sample_weight=w[ix])
        p[key] = fit.predict(x)
    for k, flag in [("mixture", False), ("expanded", True)]:
        p[k] = mixture(d, w, flag)
    return p


def run(data, side):
    d, train, test = split(data, side)
    p = fit(d, train)
    e = losses(d, test, p)
    mse = average(e)
    rng = np.random.default_rng(2345)
    reps = [compare(average(losses(d, test, p, rng))) for _ in range(N)]
    project = {k: d["project"][s[0]] for k, s in test.items()}
    omit = {
        j: compare(average(e, [k for k, v in project.items() if v != j]))
        for j in sorted(set(project.values()))
    }
    return {"mse": mse, "gain": compare(mse), "bounds": intervals(reps), "omit": omit}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    d = load(args.folder, extend=True)
    out = {"plan": sha256((HERE / "MIX.md").read_bytes()).hexdigest()}
    for j, k in enumerate(("reverse", "forward", "new")):
        out[k] = run(d, j)
        print(
            k,
            out[k]["gain"]["tree_pair_vs_tree"],
            out[k]["gain"]["expanded_vs_mixture"],
            flush=True,
        )
    write(out, "mix.json", args.check)
