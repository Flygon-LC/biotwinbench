"""Score the developmental trajectory and distributional baselines."""

from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

from biotwinbench.simulators.telomere_hematology import (
    age_posterior,
    distribution_loss,
    path_fit,
)

from .evaluate import HERE, ci, gain, main, tidy
from .sources import load


def select(data, what):
    z, s = data
    a, l, n, m = z[:, :4].T
    both = [a, l, n, m]
    if what == "bulk":
        both = [a, l]
    if what == "average":
        both = [a, l, (n + m) / 2]
    if what == "naive":
        both = [a, l, n]
    if what == "memory":
        both = [a, l, m]
    if what == "sorted":
        both = [a, n, m]
    return np.column_stack(both), s


def restrict(data, index):
    return data[0][index], data[1][index]


def posterior(train, test, k):
    a = select(train, k)
    z, s = select(test, k)
    p = age_posterior(a, z[:, 1:], s, k)
    return distribution_loss(a[0][:, 0], p, z[:, 0])


def control(train, test, tag, h):
    z, s = train
    y, r = test
    a = np.column_stack([z[:, 1:], s])
    b = np.column_stack([y[:, 1:], r])
    if tag == "kernel":
        scale = a.std(0)
        log = -cdist(b / scale, a / scale, "sqeuclidean") / (2 * h * h)
        w = np.exp(log - log.max(1, keepdims=True))
    else:
        trees = ExtraTreesRegressor(
            n_estimators=100, min_samples_leaf=h, random_state=149
        ).fit(a, z[:, 0])
        w = np.zeros((len(y), len(z)))
        for p, q in zip(trees.apply(a).T, trees.apply(b).T, strict=True):
            w += (q[:, None] == p[None, :]) / np.bincount(p)[q, None]
    return distribution_loss(z[:, 0], w / w.sum(1, keepdims=True), y[:, 0])


def tune(train, test, k, tag):
    a, b = select(train, k), select(test, k)
    risk = {}
    for h in [0.12, 0.24, 0.48, 0.96] if tag == "kernel" else [2, 5, 10, 20]:
        scores = []
        for i, j in KFold(5, shuffle=True, random_state=149).split(a[0]):
            scores.extend(control(restrict(a, i), restrict(a, j), tag, h)["crps"])
        risk[h] = np.mean(scores)
    h = min(risk, key=risk.get)
    return control(a, b, tag, h), {"h": h, "risk": risk}


def bands(test):
    a = test[0][:, 0]
    return {
        "all": a >= 0,
        "after": a >= 1,
        "child": (a >= 1) & (a < 18),
        "adult": a >= 18,
    }


def score(loss, test):
    rng = np.random.default_rng(129)
    out = {}
    for b, i in bands(test).items():
        w = rng.multinomial(int(i.sum()), np.full(i.sum(), 1 / i.sum()), 2000)
        base = loss["full"]["crps"][i]
        report = {}
        for k, v in loss.items():
            target = v["crps"][i]
            report[k] = {
                "crps": target.mean(),
                "rmse": np.sqrt(v["mse"][i].mean()),
                "coverage": v["coverage"][i].mean(),
                "width": v["width"][i].mean(),
                "gain": gain(base.mean(), target.mean()),
                "paired": ci(gain(w @ base, w @ target)),
            }
        out[b] = {"n": i.sum(), "scores": report}
    return out


def rates(data):
    def slope(d):
        co = path_fit(d)[0][2:]
        return 1000 * (co[:, 1] - co[:, 2])

    rng = np.random.default_rng(517)
    n = len(data[0])
    draws = np.array(
        [slope(restrict(data, rng.integers(0, n, n))) for _ in range(2000)]
    )
    return {"bp": slope(data), "interval": np.percentile(draws, [2.5, 97.5], axis=0)}


def sensitivity(train, test):
    out = {}
    rng = np.random.default_rng(317)
    n = len(train[0])
    for _ in range(20):
        subset = restrict(train, rng.permutation(n)[: round(0.8 * n)])
        losses = {
            k: posterior(subset, test, k)["crps"] for k in ("full", "bulk", "average")
        }
        for b, i in bands(test).items():
            for k in ("bulk", "average"):
                out.setdefault(b + k, []).append(
                    gain(losses["full"][i].mean(), losses[k][i].mean())
                )
    return {k: [min(v), max(v)] for k, v in out.items()}


def run(folder, download):
    panels = {
        k: restrict(v, np.isfinite(v[0][:, :4]).all(1))
        for k, v in load(folder, download).items()
    }
    out = {"plan": sha256((HERE / "STAGES.md").read_bytes()).hexdigest()}
    for name, test in panels.items():
        train = panels["fresh" if name == "frozen" else "frozen"]
        losses = {
            k: posterior(train, test, k)
            for k in [
                "full",
                "bulk",
                "average",
                "naive",
                "memory",
                "sorted",
                "independent",
                "early",
                "common",
            ]
        }
        settings = {}
        for tag in ["kernel", "trees"]:
            for k in ["full", "bulk", "average"]:
                key = tag + k
                losses[key], settings[key] = tune(train, test, k, tag)
        out[name] = {
            "slopes": rates(test),
            "check": sensitivity(train, test),
            "settings": settings,
            "bands": score(losses, test),
        }
    return tidy(out)


if __name__ == "__main__":
    main(run, "stages.json")
