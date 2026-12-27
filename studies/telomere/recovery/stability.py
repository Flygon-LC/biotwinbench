"""Post-score scale correction and simple paired-assay controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_recovery import crossfit, path

from .evaluate import HERE, clean, comparison, load
from .overhang import partial

LOCK = "c23409901b9fa4bf61a52cbb4014a1beb99885bc6ea45154a39625766108e970"


def controls(age, total, y, right, opposite):
    idx = np.arange(len(age))
    groups = [idx[right], idx[~right]] if opposite else [[i] for i in idx]
    output = {k: np.empty_like(y) for k in ("age", "simple", "age_total", "total")}
    for group in groups:
        train = ~np.isin(idx, group)

        def fit(x, response, train=train):
            a = np.column_stack([np.ones(len(y)), x])
            return a @ np.linalg.lstsq(a[train], response[train], rcond=None)[0]

        base = fit(age, y)
        center = fit(age, total)
        scale = np.std((y - base)[train]) / np.std((total - center)[train])
        output["simple"][group] = (base + partial() * scale * (total - center))[group]
        output["age"][group] = base[group]
        output["age_total"][group] = fit(np.column_stack([age, total]), y)[group]
        output["total"][group] = fit(total, y)[group]
    return output


def assess(data, tissue, opposite):
    right = data[:, 3] == 1
    j = 13 if tissue == "blood" else 15
    total, y = data[:, j : j + 2].T
    x = np.column_stack([data[:, :12], data[:, 28 - j]])
    output = controls(data[:, 0], total, y, right, opposite)
    pairs = [
        ("age", "simple"),
        ("age_total", "simple"),
        ("total", "simple"),
        ("age", "age_total"),
    ]
    for q, name in [(False, "linear"), (True, "quadratic")]:
        # Recover both scales without redoing inner fits.
        base, sy, folds = crossfit(x, y, q, right, opposite, True)
        center, sx, other = crossfit(x, total, q, right, opposite, True)
        output[name] = base
        output[name + "_cv"] = base + partial() * (sy / sx) * (total - center)
        prior = np.empty_like(y)
        for (train, test, k), (_, _, h) in zip(folds, other, strict=True):
            a = np.std(y[train] - path(x, y, train, train, q)[:, k])
            b = np.std(total[train] - path(x, total, train, train, q)[:, h])
            prior[test] = base[test] + partial() * (a / b) * (
                total[test] - center[test]
            )
        output[name + "_old"] = prior
        pairs.extend((key, name + "_cv") for key in [name, name + "_old", "age_total"])
    errors = {k: (v - y) ** 2 for k, v in output.items()}
    return {
        "rmse": {k: np.sqrt(v.mean()) for k, v in errors.items()},
        "tests": {
            n + "_vs_" + m: comparison(errors[m], errors[n], right) for m, n in pairs
        },
    }


def study(data):
    if sha256((HERE / "STABILITY.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Check correction design")
    return {
        "protocol": LOCK,
        **{
            t: {
                s: assess(data, t, o)
                for s, o in [("person", False), ("procedure", True)]
            }
            for t in ("blood", "liver")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (
        json.dumps(clean(study(load(args.folder))), indent=2, allow_nan=False) + "\n"
    )
    out = HERE / "stability.json"
    if args.check:
        if out.read_text() != result:
            raise SystemExit("Stability replay mismatch")
        print("Stability replay matches.")
    else:
        out.write_text(result)
