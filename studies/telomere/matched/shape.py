"""Do the two published studies agree on distribution shapes as well as means?"""

import json

import numpy as np

from biotwinbench.simulators.telomere_matched import shape_predict

from .study import HERE, LABELS, verify

LOCK = "e90cceab95dba45153a51cf962ffcb0ca7ba0a70dc070e619470df386937c1c3"


def design(pair):
    def shape(data):
        return [
            np.log(np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9]) / a.mean()) for a in data
        ]

    groups, z, x, y = [], [], [], []
    for key, src, dst in zip(LABELS, *pair, strict=True):
        if min(map(len, src + dst)) < 5:
            continue
        groups.append(int(key[:-1]))
        z.append(
            [
                [
                    key[-1] == "p",
                    i,
                    np.log(a.mean()),
                    np.log(a.mean()) ** 2,
                    np.log(len(a)),
                ]
                for i, a in enumerate(src)
            ]
        )
        x.append(shape(src))
        y.append(shape(dst))
    return tuple(np.asarray(a) for a in [z, x, y, groups])


def loss(z, x, y, groups):
    pred = shape_predict(z, x, y, groups)
    return {k: ((p - y) ** 2).mean((1, 2)) for k, p in pred.items()}


def summary(z, x, y, g):
    keys = np.unique(g)
    masks = keys[:, None] == g
    errors = loss(z, x, y, g)
    delta = errors["swapped"] - errors["fixed"]
    null = np.zeros(1)
    for d in masks @ delta:
        null = np.r_[null + d, null - d]
    results = {
        "correct": int((delta > 0).sum()),
        "n": len(g),
        "swap": np.mean(null >= delta.sum() - 1e-12),
        "rmse": {k: np.sqrt(v.mean()) for k, v in errors.items()},
    }
    drops = [loss(*(a[~m] for a in [z, x, y, g])) for m in masks]
    w = (
        np.random.default_rng(84345).multinomial(
            len(keys), np.ones(len(keys)) / len(keys), size=20000
        )
        @ masks
    )
    a = errors["shrunk"]
    for k, b in errors.items():
        if k == "shrunk":
            continue
        omit = [100 * (1 - v["shrunk"].sum() / v[k].sum()) for v in drops]
        results[k] = {
            "gain": 100 * (1 - a.sum() / b.sum()),
            "bounds": np.percentile(
                100 * (1 - (w @ a) / (w @ b)), [2.5, 97.5]
            ).tolist(),
            "omit": [min(omit), max(omit)],
        }
    return results


def run(pair):
    verify((HERE / "SHAPE.md").read_bytes(), LOCK)
    results = {
        "primary": summary(*design(pair)),
        "reverse": summary(*design(pair[::-1])),
    }
    return json.loads(
        json.dumps(results, allow_nan=False), parse_float=lambda x: round(float(x), 9)
    )
