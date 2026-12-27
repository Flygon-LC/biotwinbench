"""Bidirectional transfer with ranking and full two-study refits."""

import json
from hashlib import sha256

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_heldpanel import SUBSETS, fit

from . import sources, transfer
from .evaluate import HERE, info, pair, ranges


def performance(y, p, h):
    order = np.argsort(-p)
    ends = np.r_[np.diff(p[order]) != 0, True]
    tp = y[order].cumsum()[ends]
    count = np.flatnonzero(ends) + 1
    ap = np.diff(np.r_[0, tp]) @ (tp / count) / y.sum()
    hits = n = 0
    for group in np.unique(h):
        ii = h == group
        if 0 < y[ii].sum() < ii.sum():
            a, b = pair(rankdata(p[ii]), y[ii])
            hits += a
            n += b
    return {**info(y, p), "ap": ap, "within": hits / n if n else None, "pairs": n}


def compare(source, dest):
    a, y, _ = source
    b, t, h = dest
    if len(np.unique(y)) < 2 or len(np.unique(t)) < 2:
        return None
    a, b = transfer.transform(a, True), transfer.transform(b, True)
    models = {}
    params = {}
    for k, subset in SUBSETS.items():
        model = fit(a[:, subset], y)
        slopes = model.coef[1:] / model.scale
        coefs = np.r_[model.coef[0] - slopes @ model.center, slopes]
        prediction = model.predict(b[:, subset])
        params[k] = coefs.tolist()
        models[k] = performance(t, prediction, h)
    if not models["both"]["pairs"]:
        return None
    by_model = {
        k: {
            key: models["both"][key] - models[k][key]
            for key in ("auc", "ap", "within", "brier")
        }
        for k in ("content", "activity")
    }
    return {
        "models": models,
        "parameters": params,
        "differences": by_model,
        "training_frequency": info(t, np.full(len(t), y.mean())),
        "target_oracle": info(t, np.full(len(t), t.mean())),
    }


def both(folder, download=False):
    x, y, g, f, _ = sources.load(folder, download)
    keep = ~f.any(axis=1)
    main = np.column_stack([x[:, 0], x[:, 1] >= np.log2(3)])
    a, b = transfer.liposarcoma()
    hist = np.array(list(json.loads((HERE / "limits.json").read_text())["dd"]))
    return (main[keep], y[keep], g[keep]), (a, b, hist)


def run(folder, download=False, reps=2000):
    cell, tumor = both(folder, download)
    result = {
        "plan": sha256((HERE / "REVERSE.md").read_bytes()).hexdigest(),
        "forward": compare(cell, tumor),
        "reverse": compare(tumor, cell),
    }
    rng = np.random.default_rng(42583)
    ids = [np.flatnonzero(cell[2] == g) for g in np.unique(cell[2])]
    draws = {"forward": [], "reverse": []}
    for _ in range(reps):
        i = np.concatenate([rng.choice(a, len(a)) for a in ids])
        j = rng.integers(len(tumor[1]), size=len(tumor[1]))
        a = tuple(v[i] for v in cell)
        b = tuple(v[j] for v in tumor)
        for key, src, dst in [("forward", a, b), ("reverse", b, a)]:
            d = compare(src, dst)
            if d:
                draws[key].append(d["differences"])
    for key, items in draws.items():
        result[key]["draws"] = len(items)
        result[key]["intervals"] = {
            k: {m: ranges([q[k][m] for q in items]) for m in metrics}
            for k, metrics in result[key]["differences"].items()
        }
    result["passed"] = all(
        result[d]["intervals"][k][m][0] > 0
        for d in draws
        for k in ("content", "activity")
        for m in ("auc", "ap", "within")
    )
    return result
