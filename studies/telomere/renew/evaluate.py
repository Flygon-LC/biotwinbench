"""Predeclared batch transport contrasts. Store only aggregate comparisons."""

import json
import os
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_renew as model

from .sources import HERE, read

PLAN = "d4c85d63eba3a83aace2da786590119ad94f1126e4db4f1e4eae442a48c9d923"


def gain(new, base):
    return 100 * (1 - new / base)


def interval(point, values):
    return [float(point), *np.percentile(values, [2.5, 97.5]).tolist()]


def accuracy(y, p):
    i, j = np.triu_indices(len(y), 1)
    ok = y[i] != y[j]
    return float((1 + np.sign((p[i] - p[j]) * (y[i] - y[j]))[ok].mean()) * 50)


def scores(y, p):
    e = p - y
    return {
        "mse": float(e @ e / len(y)),
        "mae": float(abs(e).mean()),
        "variance": float(e.var()),
        "bias": float(e.mean()),
        "ordered": accuracy(y, p),
    }


def strata(y, p, d):
    result = {}
    for k, m in [
        ("present", d["z"] > 0),
        ("below98", d["group"] == 1),
        ("atLeast98", d["group"] == 2),
    ]:
        if m.sum() < 10:
            continue
        a, b = [scores(y[m], p[v][m]) for v in ("linear", "signal")]
        result[k] = {
            "n": int(m.sum()),
            "gain": gain(b["mse"], a["mse"]),
            "ordered": [a["ordered"], b["ordered"]],
        }
    return result


def permute(d, p, rng):
    # The signal model is additive in the rank. Recover its fitted contribution
    # on this batch and shuffle only that column, leaving the scaling unchanged.
    x, z = d["x"][:, :3], d["z"]
    a = model.features(x, z)["signal"]
    design = np.column_stack((np.ones(len(a)), a))
    coef = np.linalg.lstsq(design, p, rcond=None)[0]
    np.testing.assert_allclose(design @ coef, p, atol=1e-10)
    effect = a[:, -1] * coef[-1]
    block = (
        np.minimum(3, (model.ranks(x[:, 1]) * 4).astype(int))
        + 4 * (z > 0)
        + 8 * d["group"]
    )
    groups = [
        np.flatnonzero(block == i)
        for i in np.unique(block)
        if np.ptp(z[block == i]) > 0
    ]
    e = p - d["y"]
    costs = []
    for _ in range(999):
        moved = effect.copy()
        for idx in groups:
            moved[idx] = rng.permutation(effect[idx])
        costs.append(np.mean((e + (moved - effect)) ** 2))
    return {
        "movable": sum(map(len, groups)),
        "tail": float((1 + np.sum(costs <= np.mean(e**2) + 1e-12)) / 1000),
        "median_mse": float(np.median(costs)),
    }


def inputs(d, idx):
    return model.features(d["x"][idx, :3], d["z"][idx])


def contrast(source, target, seed, local=None):
    n, m = (len(d["y"]) for d in (source, target))
    folds = model.partition(n, seed)
    src, dst = inputs(source, np.arange(n)), inputs(target, np.arange(m))
    y = target["y"]
    p = model.transfer(src, source["y"], folds, dst)
    report = {
        "n": m,
        "train": n,
        "scores": {k: scores(y, v) for k, v in p.items()},
        "strata": strata(y, p, target),
        "shuffle": permute(target, p["signal"], np.random.default_rng(seed + 100)),
    }
    e = p["linear"] - y
    delta = p["signal"] - p["linear"]
    report["blend"] = [float(np.mean(t)) for t in (e**2, 2 * e * delta, delta**2)]
    expanded = {**p, **(local or {})}
    costs = {k: [float(np.mean((v - y) ** 2))] for k, v in expanded.items()}
    comparisons = [("signal", k) for k in p if k != "signal"] + [
        ("rich", "quadratic"),
        ("rawSignal", "raw"),
    ]
    rng = np.random.default_rng(seed)
    fixed = [costs["signal"][0]]
    for _ in range(1000):
        i = rng.integers(n, size=n)
        j = rng.integers(m, size=m)
        refits = model.transfer(
            inputs(source, i), source["y"][i], folds[i], inputs(target, j)
        )
        for k, v in refits.items():
            costs[k].append(np.mean((v - y[j]) ** 2))
        if local:
            fixed.append(np.mean((p["signal"][j] - y[j]) ** 2))
            for k, v in local.items():
                costs[k].append(np.mean((v[j] - y[j]) ** 2))

    def change(a, b):
        diff = gain(np.array(a), np.array(b))
        return interval(diff[0], diff[1:])

    report["change"] = {a + "_" + b: change(costs[a], costs[b]) for a, b in comparisons}
    report["passes"] = all(
        report["change"]["signal_" + k][1] > 0 for k in ["linear", "quadratic"]
    )
    report["amount"] = report["passes"] and report["change"]["signal_flag"][1] > 0
    if local:
        report["local"] = {
            k: {"score": scores(y, v), "change": change(fixed, costs[k])}
            for k, v in local.items()
        }
    return report


def run(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    data, drops = read(folder, download)
    results = {}
    for i, (a, b) in enumerate(
        [("spain", "uk"), ("uk", "spain"), ("spain", "germany"), ("uk", "germany")]
    ):
        d = data[b]
        local = (
            None
            if b == "germany"
            else model.local(
                d["x"], d["z"], d["y"], model.partition(len(d["y"]), 5710 + i)
            )
        )
        results[a + "_" + b] = contrast(data[a], d, 5720 + i, local)
    cll = [results[k] for k in ("spain_uk", "uk_spain")]
    return {
        "plan": PLAN,
        "excluded": drops,
        "tests": results,
        "cll": all(t["passes"] for t in cll),
        "amount": all(t["amount"] for t in cll),
        "germany": all(
            t["passes"] for k, t in results.items() if k.endswith("germany")
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(os.environ["RENEW_DATA"]), indent=2, allow_nan=False))
