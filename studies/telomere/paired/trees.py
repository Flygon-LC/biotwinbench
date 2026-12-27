"""Optional post-score nonlinear comparison on the UK panels."""

import argparse
import json

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from studies.telomere.colonylink.evaluate import compare
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE, SEED
from .sources import load
from .state import OFFSET


def tree(x, y, fold):
    errors = np.empty(len(y))
    for k in np.unique(fold):
        train = fold != k
        model = ExtraTreesRegressor(
            n_estimators=160,
            min_samples_leaf=8,
            max_features=1.0,
            random_state=193,
            n_jobs=1,
        )
        model.fit(x[train], y[train])
        errors[~train] = model.predict(x[~train]) - y[~train]
    return errors**2


def study(panel, z):
    out = {}
    folds = np.random.default_rng(SEED).permutation(len(z)) % 10
    for name, i in [("length", 2), ("content", 0)]:
        ok = np.isfinite(panel[:, i : i + 2]).all(1)
        x = np.column_stack((z[ok, 1:], panel[ok, i]))
        y = panel[ok, i + 1]
        status = z[ok, 0]
        f = folds[ok]
        base = tree(x, y, f)
        fixed = tree(x, y - status * OFFSET, f)
        free = tree(np.column_stack((x, status)), y, f)
        out[name] = {
            "fixed": compare(base, fixed),
            "free": compare(base, free),
            "vs_free": compare(free, fixed),
        }
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    _, p, z = load(args.folder)
    text = json.dumps(clean(study(p, z)), indent=2, allow_nan=False) + "\n"
    if args.check:
        if text != (HERE / "trees.json").read_text():
            raise SystemExit("Tree replay mismatch")
        print("Optional tree comparison matched.")
    else:
        print(text, end="")
