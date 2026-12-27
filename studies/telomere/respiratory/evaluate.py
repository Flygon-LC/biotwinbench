"""Cross-study, fixed-panel tests. Only aggregate summaries are returned."""

import itertools
import math

import numpy as np

from biotwinbench.simulators.telomere_respiratory import (
    INTERACTION,
    build,
    fit,
    loss,
    tune,
)

from . import sources as s

MODES = (
    "demo",
    "immune",
    "no_shelterin",
    "no_polymerase",
    "add",
    "link",
    "flex",
    "flex_link",
)


def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if not math.isfinite(v):
        raise ValueError("Nonfinite")
    return round(float(v), 7)


def pct(a, b):
    return 100 * (1 - a / b)


def interval(v):
    return np.quantile(v, [0.025, 0.975]).tolist()


def resample(rng, st):
    n = len(st.time)
    return rng.multinomial(n, np.ones(n) / n)


def primary(train, test, details=True, seed=251260):
    fits = {}
    errors = {"chance": np.full(len(test.i), np.log(2.0))}
    scores = {}
    for mode in MODES:
        des = build(train, mode)
        fits[mode] = des
        b, p = tune(des)
        margins = test.pairs(mode) @ b
        errors[mode] = loss(margins)
        scores[mode] = {
            "loss": errors[mode].mean(),
            "c": np.mean((margins > 0) + 0.5 * (margins == 0)),
            "penalty": p,
        }
        if mode == "link":
            scores[mode]["interaction"] = b[-1]
    gains = {
        k: pct(errors["link"].mean(), v.mean())
        for k, v in errors.items()
        if k not in ("link", "flex", "flex_link")
    }
    result = {
        "people": len(test.time),
        "events": test.status.sum(),
        "pairs": len(test.i),
        "scores": scores,
        "gain": gains,
        "flex_gain": pct(errors["flex_link"].mean(), errors["flex"].mean()),
    }
    if not details:
        return result
    rng = np.random.default_rng(seed)
    n = len(test.time)

    def gain(counts):
        w = test.weights(counts)
        return pct(w @ errors["link"], w @ errors["add"])

    result["worst_deletion"] = min(gain(1 - np.eye(n)[i]) for i in range(n))
    result["target_range"] = interval([gain(resample(rng, test)) for _ in range(2000)])
    refit = []
    for _ in range(500):
        counts = [resample(rng, t) for t in train]
        w = test.weights(resample(rng, test))
        refit_losses = [
            w @ loss(test.pairs(mode) @ tune(fits[mode], counts)[0])
            for mode in ("link", "add")
        ]
        refit.append(pct(*refit_losses))
    result["refit_range"] = interval(refit)
    result["refit_median"] = np.median(refit)
    null = []
    for _ in range(499):
        perms = [rng.permutation(len(t.time)) for t in train]
        b, _ = tune(build(train, "link", perms))
        fake = test.pairs("link", permutation=rng.permutation(n)) @ b
        null.append(loss(fake).mean())
    result["shuffle_tail"] = (
        1 + np.sum(np.asarray(null) <= errors["link"].mean() + 1e-12)
    ) / 500
    result["penalty_check"] = {}
    for mult in [0.5, 2]:
        st, x, *_ = fits["link"][0]
        b = fit(x, st.weights(), mult * scores["link"]["penalty"])
        result["penalty_check"][str(mult)] = pct(
            loss(test.pairs("link") @ b).mean(), errors["add"].mean()
        )
    panels = list(s.PANELS)
    other = {}
    for i, j in itertools.combinations(range(7), 2):
        if (i, j) == INTERACTION:
            continue
        b, _ = tune(build(train, "link", link=(i, j)))
        margins = test.pairs("link", link=(i, j)) @ b
        other[panels[i] + "+" + panels[j]] = pct(
            loss(margins).mean(), errors["add"].mean()
        )
    result["other"] = other
    result["rank_of_21"] = 1 + sum(v > gains["add"] for v in other.values())
    return result


def deletions(a, b):
    out = {}
    for gene in (s.PANELS["shelterin"] + " " + s.PANELS["polymerase"]).split():
        train, test = s.study(a, gene), s.study(b, gene)
        out[gene] = pct(
            *[
                loss(test.pairs(k) @ tune(build([train], k))[0]).mean()
                for k in ("link", "add")
            ]
        )
    return out


def decision(r):
    return {
        "size": r["people"] >= 30 and r["events"] >= 10,
        "all_basic": min(r["gain"].values()) > 0,
        "product": r["gain"]["add"] >= 2,
        "uncertainty": min(r["target_range"][0], r["refit_range"][0]) > 0,
        "people": r["worst_deletion"] > 0,
        "genes": min(r["omit"].values()) > 0,
        "flexible": r["flex_gain"] > 0,
        "shuffle": r["shuffle_tail"] <= 0.05,
    }


def run(raw):
    cohorts = {k: s.study(val) for k, val in raw.items()}
    fit = cohorts["28042"]
    out = {"probes": {k: v[2] for k, v in raw.items()}}
    for k in ["27957", "93606"]:
        result = primary([fit], cohorts[k], seed=int(k))
        result["omit"] = deletions(raw["28042"], raw[k])
        result["criteria"] = decision(result)
        out[k] = result
        print("Evaluated", k, flush=True)
    out["reverse"] = primary([cohorts["27957"]], fit, False)
    out["pooled"] = primary([cohorts["27957"], fit], cohorts["93606"], False)
    return clean(out)
