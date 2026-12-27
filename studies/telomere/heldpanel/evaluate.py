"""Reproduce the prespecified held-category comparisons and specificity checks."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_heldpanel import SUBSETS, folds, outside, predict

from . import sources

HERE = Path(__file__).resolve().parent
SINGLES = ("content", "activity")


def pair(ranks, y):
    n = int(y.sum())
    return ranks @ y - n * (n + 1) / 2, n * (len(y) - n)


def auc(x, y):
    wins, total = pair(rankdata(x), y)
    return float(wins / total) if total else None


def info(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "brier": np.mean((p - y) ** 2),
        "logloss": -np.mean(xlogy(y, p) + xlogy(1 - y, 1 - p)),
        "auc": auc(p, y),
        "predicted": p.mean(),
    }


def gain(base, added):
    return 100 * (1 - added / base)


def describe(y, out):
    row = {k: info(y, p) for k, p in out.items()}
    return {
        "n": len(y),
        "positive": int(y.sum()),
        "models": row,
        "gain": {k: gain(row[k]["brier"], row["both"]["brier"]) for k in SINGLES},
    }


def ranges(samples):
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def bootstrap(y, out, g, seed, reps=4000):
    """Paired within-category draws and a separate whole-category draw."""
    rng = np.random.default_rng(seed)
    errs = np.column_stack([(out[k] - y) ** 2 for k in (*SINGLES, "both")])
    sums = np.zeros((reps, 3))
    blocks = []
    for _, _, test in folds(g):
        block = errs[test]
        blocks.append(block.sum(axis=0))
        sums += block[rng.integers(len(block), size=(reps, len(block)))].sum(axis=1)
    clusters = np.asarray(blocks)[
        rng.integers(len(blocks), size=(reps, len(blocks)))
    ].sum(axis=1)
    return {
        k: {
            "line": ranges(gain(sums[:, j], sums[:, 2])),
            "category": ranges(gain(clusters[:, j], clusters[:, 2])),
        }
        for j, k in enumerate(SINGLES)
    }


def summary(x, y, g, tune=False):
    out, settings = predict(x, y, g, tune=tune)
    r = describe(y, out)
    r["paired"] = bootstrap(y, out, g, 18276)
    r["groups"] = {
        str(name): describe(y[test], {k: v[test] for k, v in out.items()})
        for name, _, test in folds(g)
    }
    r["balanced"] = {
        k: np.mean([v["models"][k]["brier"] for v in r["groups"].values()]) for k in out
    }
    if tune:
        r["chosen"] = settings
    return r


def direction(content, y, g, seed=2346, reps=4999):
    rng = np.random.default_rng(seed)
    wins = pairs = 0
    null = np.zeros(reps)
    table = {}
    for name, _, test in folds(g):
        r = rankdata(content[test])
        a, b = pair(r, y[test])
        table[str(name)] = float(a / b) if b else None
        if b:
            wins += a
            pairs += b
            n = int(y[test].sum())
            null += (
                rng.permuted(np.broadcast_to(r, (reps, len(r))), axis=1)[:, :n].sum(
                    axis=1
                )
                - n * (n + 1) / 2
            )
    return {
        "pooled": auc(content, y),
        "within": wins / pairs,
        "groups": table,
        "pairs": pairs,
        "tail": (1 + int(np.sum(null >= wins))) / (reps + 1),
    }


def strata(g, x):
    """Use internal quantiles, preserving ties and category boundaries."""
    for _, _, test in folds(g):
        idx = np.flatnonzero(test)
        bins = np.searchsorted(np.quantile(x[idx], [0.2, 0.4, 0.6, 0.8]), x[idx])
        for b in np.unique(bins):
            yield idx[bins == b]


def specificity(x, y, g, k, observed, seed, reps=999, *, match=None):
    rng = np.random.default_rng(seed)
    (keep,) = SUBSETS[k]
    blocks = list(strata(g if match is None else match, x[:, keep]))
    random = []
    for _ in range(reps):
        fake = x.copy()
        for b in blocks:
            fake[b, 1 - keep] = rng.permutation(x[b, 1 - keep])
        p = outside(fake, y, g)
        random.append(np.mean((p - y) ** 2))
    return {
        "tail": (1 + sum(int(r <= observed) for r in random)) / (reps + 1),
        "reps": reps,
        "median": np.median(random),
        "range": ranges(random),
    }


def run(folder, download=False):
    x, y, g, flags, low = sources.load(folder, download)
    primary = ~flags.any(axis=1)
    high = primary & ~low
    result = {
        "plan": sha256((HERE / "PLAN.md").read_bytes()).hexdigest(),
        "excluded": dict(
            zip(
                ["flagged", "reference", "noncancer"],
                map(int, flags.sum(0)),
                strict=True,
            )
        ),
        "all": summary(x, y, g),
        "strong": summary(x[high], y[high], g[high]),
    }
    x, y, g = x[primary], y[primary], g[primary]
    result["direction"] = direction(x[:, 0], y, g)
    base = summary(x, y, g)
    result["fixed"] = base
    result["tuned"] = summary(x, y, g, tune=True)
    result["delete"] = {
        str(name): describe(y[keep], predict(x[keep], y[keep], g[keep])[0])["gain"]
        for name, keep, _ in folds(g)
    }
    result["shuffle"] = {
        k: specificity(x, y, g, k, base["models"]["both"]["brier"], 28179 + i)
        for i, k in enumerate(SINGLES)
    }
    result["checks"] = {
        k: {
            "margin": bool(base["gain"][k] >= 5),
            "paired": bool(base["paired"][k]["line"][0] > 0),
            "logloss": bool(
                base["models"]["both"]["logloss"] < base["models"][k]["logloss"]
            ),
            "shuffle": bool(result["shuffle"][k]["tail"] <= 0.025),
            "tuned": bool(result["tuned"]["gain"][k] > 0),
            "deletion": bool(all(v[k] > 0 for v in result["delete"].values())),
        }
        for k in SINGLES
    }
    result["passed"] = all(all(v.values()) for v in result["checks"].values())
    return result


def encode(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n"
