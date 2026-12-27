"""Whole-family validation and falsification tests for multi-year blood predictions."""

import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_forward import K, controls, folds, forecasts

from .sources import load


def samples(groups, rng, n):
    ids, ix = np.unique(groups, return_inverse=True)
    return rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=n)[:, ix]


def gain(model, control):
    return 100 * (1 - model / control)


def ci(obs, rep):
    return [float(obs), *np.percentile(rep, [2.5, 97.5]).tolist()]


def functional(p, n=2000):
    f = folds(p.family)
    y = p.target
    losses = {}
    for key, k in [("history", 0), ("own", 1), ("both", 2)]:
        design = np.column_stack([p.trend, p.past, p.markers[:, :k]])
        pred = np.empty_like(y)
        for j in range(5):
            w = np.linalg.lstsq(design[f != j], y[f != j], rcond=None)[0]
            pred[f == j] = design[f == j] @ w
        losses[key] = (pred - y) ** 2
    draws = samples(p.family, np.random.default_rng(3322), n)
    results = {}
    for a, b in [("both", "history"), ("own", "history"), ("both", "own")]:
        obs = gain(losses[a].mean(0), losses[b].mean(0))
        sim = gain(draws @ losses[a], draws @ losses[b])
        results[a + "_over_" + b] = {
            "all": ci(obs.mean(), sim.mean(1)),
            "per_measure": [ci(o, s) for o, s in zip(obs, sim.T, strict=True)],
        }
    return {
        "people": len(f),
        "families": len(np.unique(p.family)),
        "median_gap": float(np.median(p.gap)),
        "gain": results,
    }


def calculate(p, n=2000, swaps=1999):
    family, b, x, y = p.family, p.trend, p.markers, p.target
    f = folds(family)
    pred, coef = forecasts(b, x, y, f, np.ones((1, len(y))))
    hat = {k: v[0] for k, v in pred.items()}
    hat.update(controls(b, x, y, family, f))
    errors = {k: v - y for k, v in hat.items()}
    mse = {k: float(e @ e / len(y)) for k, e in errors.items()}
    rng = np.random.default_rng(76179)
    counts = samples(family, rng, n)
    fixed = {k: (counts @ (e**2)) / counts.sum(1) for k, e in errors.items()}
    refitted = {k: [] for k in pred}
    for i in range(0, n, 100):
        draw = counts[i : i + 100]
        refit, _ = forecasts(b, x, y, f, draw)
        for k, v in refit.items():
            refitted[k].extend(np.sum(draw * (v - y) ** 2, 1) / draw.sum(1))
    refitted = {k: np.array(v) for k, v in refitted.items()}
    pairs = np.array(
        [
            np.flatnonzero(family == g)
            for g in np.unique(family)
            if np.sum(family == g) == 2
        ]
    )

    def compare(a, c):
        ref = refitted if a in refitted and c in refitted else fixed
        return ci(gain(mse[a], mse[c]), gain(ref[a], ref[c]))

    comparisons = {k: compare("imported", k) for k in mse if k != "imported"}
    masked = {k: compare("masked", k) for k in ("trend", "learned_mask", "own")}

    def twins(e):
        return np.square(e[pairs[:, 0]] - e[pairs[:, 1]]).mean()

    def gains(mask):
        return {
            k: float(gain(np.sum(errors[k][mask] ** 2), np.sum(errors[c][mask] ** 2)))
            for k, c in [("imported", "own"), ("masked", "trend")]
        }

    sex = b[:, 3]
    age = 10 * b[:, 1] + 65
    other_age = age + b[:, 6]
    others = []
    for i in range(len(y)):
        pool = np.flatnonzero((family != family[i]) & (sex == sex[i]))
        if len(pool) < 10:
            raise ValueError("not enough suitable substitutes")
        closest = pool[
            np.argsort(abs(other_age[i] - other_age[pool]), kind="stable")[:10]
        ]
        others.append(rng.choice(closest, size=swaps))
    replacement = x[np.asarray(others).T, 1] - x[:, 1]
    substituted = {}
    for key, slope in [("imported", coef[0]), ("masked", K)]:
        err = ((errors[key] + replacement * slope) ** 2).mean(1)
        substituted[key] = {
            "beaten": int(np.sum(err > mse[key])),
            "median_gain": float(gain(mse[key], np.median(err))),
        }
    strata = {
        "young": age < 65,
        "old": age >= 65,
        "near": p.gap < 10,
        "far": p.gap >= 10,
        "women": sex == 1,
        "men": sex == 0,
    }
    details = {k: {"n": int(v.sum()), **gains(v)} for k, v in strata.items()}
    omit = [gains(family != g) for g in np.unique(family)]
    extra = (
        all(comparisons[k][1] > 0 for k in ("own", "own_linear", "own_quadratic"))
        and substituted["imported"]["beaten"] >= 1950
        and all(details[k]["imported"] > 0 for k in ("near", "far"))
    )
    return {
        "people": len(y),
        "families": len(set(family)),
        "returning_pairs": len(pairs),
        "gap": np.percentile(p.gap, [0, 50, 100]).tolist(),
        "age": np.percentile(age, [0, 50, 100]).tolist(),
        "draws": n,
        "substitutions": swaps,
        "rmse": {k: float(np.sqrt(v)) for k, v in mse.items()},
        "gain": comparisons,
        "masked": masked,
        "paired_gain": {
            k: compare(k, "own")
            for k in ("paired", "paired_linear", "paired_quadratic")
        },
        "difference_gain": {
            k: {
                "all": float(gain(v.var(), errors["own"].var())),
                "within": float(gain(twins(v), twins(errors["own"]))),
            }
            for k, v in errors.items()
        },
        "strata": details,
        "worst_omission": {k: min(o[k] for o in omit) for k in omit[0]},
        "substituted": substituted,
        "input_pass": bool(extra),
        "model_pass": bool(
            extra
            and all(
                comparisons[k][1] > 0
                for k in ("paired", "paired_linear", "paired_quadratic")
            )
        ),
        "mask_pass": bool(
            masked["trend"][1] > 0 and substituted["masked"]["beaten"] >= 1950
        ),
    }


def run(folder, download=False):
    a, b = load(folder, download)
    return {"telomere": calculate(a), "function": functional(b)}


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
