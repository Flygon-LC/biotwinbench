"""All-pair checks chosen after seeing the outcome. Each pair is scored once."""

from hashlib import sha256
from itertools import combinations_with_replacement

import numpy as np

from biotwinbench.simulators import telomere_rearrangement as m
from biotwinbench.simulators.telomere_respiratory import fit, loss

from .evaluate import clean, gain
from .sources import HERE

LOCK = "e2e706b30f7d9109093d759ae21be3392084149333be365bb280a91a8a712da0"


def blocks(folds, i, j):
    for f, g in combinations_with_replacement(range(5), 2):
        mask = (folds != f) & (folds != g)
        take = ((folds[i] == f) & (folds[j] == g)) | ((folds[i] == g) & (folds[j] == f))
        if take.any():
            yield mask, mask[i] & mask[j], take


def score(x, p, w, i, j, parts):
    margin = np.full(len(i), np.nan)
    z = x[i] - x[j]
    v = w[i] * w[j]
    for keep, train, test in parts:
        weights = w * keep
        a = np.average(x, axis=0, weights=weights)
        s = np.sqrt(np.average((x - a) ** 2, axis=0, weights=weights))
        s = np.where(s < 1e-10, 1, s)
        b = fit(z[train] / s, v[train], p)
        margin[test] = z[test] @ (b / s)
    if not np.isfinite(margin).all():
        raise ValueError("Incomplete pairs")
    return margin


def ratio(a, b, seed):
    rng = np.random.default_rng(seed)
    feat = {
        k: (a.features(k), b.features(k))
        for k in ("ratio", "base", "host", "tumor", "both")
    }

    def run(v, w):
        costs = {"zero": w @ (b.y**2)}
        for k, (x, y) in feat.items():
            r, _ = m.ridge(x, a.y, v, a.folds)
            costs[k] = w @ ((b.y - m.predict(r, y)) ** 2)
        return {k: gain(costs["ratio"], c) for k, c in costs.items() if k != "ratio"}

    values = run(np.ones(a.n), np.ones(b.n))
    draws = [list(run(draw(a.n, rng), draw(b.n, rng)).values()) for _ in range(2000)]
    return {
        "gains": values,
        "ranges": dict(
            zip(values, np.quantile(draws, [0.025, 0.975], axis=0).T, strict=True)
        ),
    }


def draw(n, rng):
    return rng.multinomial(n, np.ones(n) / n)


def run(uk, es):
    if sha256((HERE / "ROBUSTNESS.md").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Changed plan")
    a, b = m.Batch(uk, "uk"), m.Batch(es, "spain")
    known = es[:, 6] >= 0
    t, d = es[known, 5:7].T
    n = len(t)
    i, j = np.where((t[:, None] < t[None, :]) & (d[:, None] == 1))
    matrix = np.column_stack([b.context, b.base, b.y])[known]
    h, tum, r, product = [x[known] for x in (b.h, b.t, b.r, b.sub * b.t)]
    inputs = {
        "base": matrix,
        "host": np.column_stack([matrix, h]),
        "tumor": np.column_stack([matrix, tum]),
        "both": np.column_stack([matrix, h, tum]),
        "ratio": np.column_stack([matrix, r]),
        "host_ratio": np.column_stack([matrix, h, r]),
        "interaction": np.column_stack([matrix, h, tum, product]),
    }
    contrasts = [
        ("host", "base"),
        ("both", "host"),
        ("tumor", "base"),
        ("ratio", "base"),
        ("host_ratio", "host"),
        ("uk", "base"),
        ("host_uk", "host"),
        ("host_uk", "both"),
        ("interaction", "both"),
    ]

    def compare(costs):
        return {a + "_vs_" + b: gain(costs[a], costs[b]) for a, b in contrasts}

    rng = np.random.default_rng(261227)

    def trial(seed=29552, p=0.3, boot=False, full=False):
        v, w = (draw(a.n, rng), draw(n, rng)) if boot else (np.ones(a.n), np.ones(n))
        co, _ = m.ridge(a.features("both"), a.y, v, a.folds)
        z = m.predict(co, b.features("both"))[known]
        xx = {
            **inputs,
            "uk": np.column_stack([matrix, z]),
            "host_uk": np.column_stack([matrix, h, z]),
        }
        parts = list(blocks(m.split(n, seed), i, j))
        pred = {k: score(x, p, w, i, j, parts) for k, x in xx.items()}
        s = w[i] * w[j]
        scores = {k: np.average(loss(u), weights=s) for k, u in pred.items()}
        g = compare(scores)
        if not full:
            return g
        dropped = {}
        for key, u in pred.items():
            err = loss(u)
            dropped[key] = (
                err.sum()
                - np.bincount(i, err, minlength=n)
                - np.bincount(j, err, minlength=n)
            )
        return {
            "pairs": len(i),
            "loss": scores,
            "gains": g,
            "minimum": {k: v.min() for k, v in compare(dropped).items()},
            "c": {k: np.mean((u > 0) + 0.5 * (u == 0)) for k, u in pred.items()},
        }

    out = trial(full=True)
    out["penalty"] = {str(p): trial(p=p) for p in [0.03, 1.0, 3.0]}
    z = [trial(seed=seed) for seed in range(910, 930)]
    out["split"] = {
        k: [min(t[k] for t in z), max(t[k] for t in z), sum(int(t[k] > 0) for t in z)]
        for k in out["gains"]
    }
    print("Verified 20 assignments", flush=True)
    draws = [list(trial(boot=True).values()) for _ in range(500)]
    out["ranges"] = dict(
        zip(out["gains"], np.quantile(draws, [0.025, 0.975], axis=0).T, strict=True)
    )
    return clean(
        {
            "plan": LOCK,
            "survival": out,
            "ratio": {"uk": ratio(b, a, 2642), "spain": ratio(a, b, 2641)},
        }
    )
