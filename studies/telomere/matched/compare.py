"""Post-score checks for dependence on individual chromosomes and source choice."""

import json

import numpy as np

from biotwinbench.simulators.telomere_matched import nested

from .third import inputs


def run(pair, dist):
    z, g, p, m, _ = inputs(pair, dist)
    y = np.log(p / m)
    keys = np.unique(g)
    x = z.mean(0)
    err = (x - y) ** 2
    contrasts = np.array([z[0] * z[1], z[0] ** 2, z[1] ** 2])

    def fit(use):
        a = z[:, use].T
        b = y[use, None]
        groups = g[use]
        return {
            "ridge": nested(a, b, groups)[:, 0],
            "expanded": nested(np.column_stack([a, contrasts[:, use].T]), b, groups)[
                :, 0
            ],
            "mean": np.array([b[groups != k].mean() for k in groups]),
            "sanchez": z[1, use],
            "schmidt": z[0, use],
        }

    pred = fit(np.ones(len(y), bool))
    omitted = [fit(g != i) for i in keys]
    rng = np.random.default_rng(18322)
    masks = keys[:, None] == g
    w = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), size=20000) @ masks
    flip = np.zeros(1)
    for d in masks @ (x * y):
        flip = np.r_[flip + d, flip - d]
    out = {"flip": np.mean(flip >= x @ y - 1e-12)}
    for k, v in pred.items():
        loss = (v - y) ** 2
        drop = [
            100 * (1 - err[g != j].sum() / ((p[k] - y[g != j]) ** 2).sum())
            for j, p in zip(keys, omitted, strict=True)
        ]
        out[k] = {
            "rmse": np.sqrt(loss.mean()),
            "gain": 100 * (1 - err.mean() / loss.mean()),
            "bounds": np.percentile(
                100 * (1 - (w @ err) / (w @ loss)), [2.5, 97.5]
            ).tolist(),
            "drop": [min(drop), max(drop)],
        }
    out["points"] = np.column_stack([x, y, pred["ridge"]]).tolist()
    return json.loads(
        json.dumps(out, allow_nan=False), parse_float=lambda x: round(float(x), 9)
    )
