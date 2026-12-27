"""Check dose, subgroup and panel-selection dependence without choosing a winner."""

import json
import os
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_renew as model

from .evaluate import accuracy, gain, interval
from .sources import HERE, read

PLAN = "5c25dd5750632be765bc25bd4e925e1a25f16824c13477be33afb416a5b87e3e"


def fits(a, b, i, fold, control=False):
    y = a["normal"] if control else a["y"]

    def design(d):
        x = d["x"][:, : 2 if control else 3]
        return [x, np.column_stack((x, d["z"] > 0)), np.column_stack((x, d["z"]))]

    return np.column_stack(
        [
            model.predict(v[i], y[i], u, fold[i])
            for v, u in zip(design(a), design(b), strict=True)
        ]
        + [np.zeros(len(b["z"]))]
    )


def pairs(a, b, seed):
    n, m = len(a["y"]), len(b["y"])
    rng = np.random.default_rng(8000 + seed)
    f = model.partition(n, seed)
    masks = {
        "positive": b["z"] > 0,
        "below98": b["group"] == 1,
        "atLeast98": b["group"] == 2,
        "comparison": np.ones(m, bool),
    }
    masks = {k: z for k, z in masks.items() if z.sum() > 10}
    data = {k: [] for k in masks}
    order = {}
    for r in range(1001):
        i = np.arange(n) if not r else rng.integers(n, size=n)
        p = fits(a, b, i, f)
        q = fits(a, b, i, f, True)
        for k, mask in masks.items():
            idx = np.flatnonzero(mask)
            if r:
                idx = rng.choice(idx, len(idx), replace=True)
            y = (b["normal"] if k == "comparison" else b["y"])[idx]
            pred = (q if k == "comparison" else p)[idx]
            if not r:
                order[k] = [accuracy(y, col) for col in pred[:, :3].T]
            loss = np.var(pred - y[:, None], axis=0, ddof=1)
            data[k].append(gain(loss[2], loss[[0, 1, 3]]))
    out = {}
    for k, rows in data.items():
        out[k] = {"n": int(masks[k].sum()), "order": order[k]}
        for name, v in zip(("base", "flag", "mean"), np.asarray(rows).T, strict=True):
            out[k][name] = interval(v[0], v[1:])
    return out


def loss(e, idx):
    cal, test = e[idx[:10]], e[idx[10:]]
    return np.mean((test - cal.mean(0)) ** 2, axis=0)


def draws(a, b, seed):
    n, m = len(a["y"]), len(b["y"])
    rng = np.random.default_rng(6000 + seed)

    def errors(s):
        return (
            fits(a, b, np.arange(n), model.partition(n, s))[:, [0, 2]] - b["y"][:, None]
        )

    base = errors(seed)

    def summary(v):
        x, y = np.array(v).T
        return {
            "change": float(gain(y.mean(), x.mean())),
            "wins": float(np.mean(y < x)),
        }

    out = {}
    for direction, z in [("lowest", b["z"]), ("highest", -b["z"])]:
        out[direction] = summary(
            [loss(base, np.lexsort((rng.random(m), z))) for _ in range(1000)]
        )
    points = []
    panels = []
    for j in range(50):
        e = errors(57000 + j)
        x, y = e.var(0)
        points.append(gain(y, x))
        panels.extend(loss(e, rng.permutation(m)) for _ in range(10))
    return {**out, "folds": [min(points), max(points)], "random": summary(panels)}


def run(folder, download=False):
    if sha256((HERE / "STRESS.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Stress plan changed")
    data, _ = read(folder, download)
    results = {}
    for i, (a, b) in enumerate(
        [("spain", "uk"), ("uk", "spain"), ("spain", "germany"), ("uk", "germany")]
    ):
        args = data[a], data[b], 5720 + i
        results[a + "_" + b] = {"strata": pairs(*args), "draws": draws(*args)}
    return {"plan": PLAN, "tests": results}


if __name__ == "__main__":
    print(json.dumps(run(os.environ["RENEW_DATA"]), indent=2, allow_nan=False))
