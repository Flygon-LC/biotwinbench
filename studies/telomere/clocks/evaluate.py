"""Test survey transfer and forecast later Swedish outcomes. Write aggregate results only."""

import json
import os
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clocks as model

from . import sources

CONTRASTS = [
    ("TC", "T"),
    ("TC", "C"),
    ("TC", "TG"),
    ("T", ""),
    ("C", ""),
    ("D", ""),
    ("TD", "T"),
    ("TD", "D"),
    ("CTDB", "CDB"),
    ("CTDB", "CTB"),
    ("TCD", "TC"),
    ("TCD", "CD"),
]
KEYS = list(dict.fromkeys(k for pair in CONTRASTS for k in pair))
FOCUS = CONTRASTS[:3]


def gain(new, ref):
    return 100 * (1 - new / ref)


def interval(point, draws):
    return [float(point), *np.percentile(draws, [2.5, 97.5]).tolist()]


def us_weights(s, n, rng):
    w = np.zeros((n, len(s.y)), float)
    for stratum in np.unique(s.strata):
        sel = s.strata == stratum
        vs, ix = np.unique(s.unit[sel], return_inverse=True)
        w[:, sel] = rng.multinomial(len(vs), np.full(len(vs), 1 / len(vs)), size=n)[
            :, ix
        ]
    return w


def refit(a, b, params, n=500):
    rng = np.random.default_rng(161)
    drawa, drawb = [us_weights(s, n, rng) for s in (a, b)]
    values = {k: [] for k in ("TC", "T", "C", "TG")}
    for v, w in zip(drawa, drawb, strict=True):
        ids = np.repeat(np.arange(len(v)), v.astype(int))
        for k, vs in values.items():
            hat = model.fit(a.x[ids], a.y[ids], k, "plain", params[k]).predict(b.x)
            vs.append(w @ ((hat - b.y) ** 2))
    return {k: np.array(v) for k, v in values.items()}


def swap(b, rule, cols, n=999):
    strata = np.floor(b.x[:, 0] / 10) * 2 + b.x[:, 1]
    cells = [np.flatnonzero(strata == i) for i in np.unique(strata)]
    rng = np.random.default_rng(339)
    observed = np.sum((rule.predict(b.x) - b.y) ** 2)
    vals = []
    for _ in range(n):
        z = b.x.copy()
        for ids in cells:
            z[np.ix_(ids, cols)] = b.x[np.ix_(rng.permutation(ids), cols)]
        vals.append(np.sum((rule.predict(z) - b.y) ** 2))
    return {
        "beaten": int(np.sum(np.array(vals) > observed)),
        "n": n,
        "median_gain": float(gain(observed, np.median(vals))),
    }


def survey(a, b, primary):
    f = model.groups(a.strata * 100 + a.unit)
    w = us_weights(b, 2000, np.random.default_rng(12111))
    results = {
        "train": len(a.y),
        "test": len(b.y),
        "events": int(b.y.sum()),
        "strata": len(np.unique(b.strata)),
        "units": len(np.unique(b.strata * 100 + b.unit)),
    }
    for mode in ("plain", "rich", "tree"):
        preds = {}
        params = {}
        for k in KEYS if mode == "plain" else ["TC", "T", "C", "TG"]:
            rule, params[k] = model.train(a.x, a.y, f, k, mode)
            preds[k] = rule.predict(b.x)
            if k == "TC" and mode == "plain":
                results["swaps"] = {
                    "clocks": swap(b, rule, [8, 9, 10, 11]),
                    "ts": swap(b, rule, [7]),
                }
        errors = {k: (p - b.y) ** 2 for k, p in preds.items()}
        loss = {k: float(e.mean()) for k, e in errors.items()}
        sims = {k: w @ e for k, e in errors.items()}
        comparisons = {}
        bootstrap = refit(a, b, params) if primary and mode == "plain" else None
        for k, r in CONTRASTS if mode == "plain" else FOCUS:
            obs = gain(loss[k], loss[r])
            row = {
                "gain": interval(obs, gain(sims[k], sims[r])),
                "weighted": float(gain(b.weight @ errors[k], b.weight @ errors[r])),
            }
            if (k, r) in FOCUS:
                cut = b.x[:, 0] < 65
                men = b.x[:, 1] == 1
                row["subsets"] = {
                    n: float(gain(errors[k][ids].sum(), errors[r][ids].sum()))
                    for n, ids in [
                        ("younger", cut),
                        ("older", ~cut),
                        ("men", men),
                        ("women", ~men),
                    ]
                }
                if bootstrap is not None:
                    row["refit"] = interval(obs, gain(bootstrap[k], bootstrap[r]))
            comparisons[k + "_over_" + (r or "base")] = row
        results[mode] = {
            "brier": {k or "base": z for k, z in loss.items()},
            "parameters": {k or "base": v for k, v in params.items()},
            "mean_prediction": {k or "base": float(v.mean()) for k, v in preds.items()},
            "comparisons": comparisons,
        }
    return results


def cohort(p, axis):
    y = p.y
    unique, ix = np.unique(p.group, return_inverse=True)
    rng = np.random.default_rng(803)
    w = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=2000)[
        :, ix
    ]
    out = {
        "people": len(y),
        "families": len(unique),
        "gap": np.percentile(p.trend[:, 2], [0, 50, 100]).tolist(),
    }
    for q in (False, True):
        preds = model.forecast(p, axis, q)
        errors = {k: (v - y) ** 2 for k, v in preds.items()}
        mse = {k: v.mean(0) for k, v in errors.items()}
        rep = {k: (w @ v) for k, v in errors.items()}
        comparisons = [(k, "history") for k in preds if k != "history"]
        if y.shape[1] > 1:
            comparisons.extend(
                [
                    ("combined", "both"),
                    ("combined", "grim"),
                    ("combined", "clock"),
                    ("both", "clocks"),
                ]
            )
        else:
            comparisons.extend([("ratio", "clocks"), ("clock", "clocks")])
        details = {}
        for a, b in comparisons:
            raw = gain(mse[a], mse[b])
            sim = gain(rep[a], rep[b])

            def subset(sex, k=a, r=b, errors=errors):
                mask = p.trend[:, 1] == sex
                return float(
                    gain(errors[k][mask].mean(0), errors[r][mask].mean(0)).mean()
                )

            details[a + "_over_" + b] = {
                "average": interval(raw.mean(), sim.mean(1)),
                "measures": [interval(v, u) for v, u in zip(raw, sim.T, strict=True)],
                "men": subset(1),
                "women": subset(0),
            }
        out["expanded" if q else "plain"] = {
            "rmse": {k: np.sqrt(z).tolist() for k, z in mse.items()},
            "comparisons": details,
        }
    return out


def run(folder, download=False):
    folder = sources.verify(folder, download)
    a, b = [sources.us(folder, year) for year in (1999, 2001)]
    axis = model.directions(np.vstack([a.x, b.x]), np.concatenate([a.y, b.y]))
    p, t = sources.sweden(folder)
    out = {
        "axes": {k: v.tolist() for k, v in axis.items()},
        "function": cohort(p, axis),
        "telomere": cohort(t, axis),
    }
    out["us"] = survey(a, b, True)
    out["reverse"] = survey(b, a, False)

    def passed(k, block):
        first = out["us"]["plain"]["comparisons"][k]
        return bool(
            min(
                first["gain"][1],
                first["refit"][1],
                first["weighted"],
                out["reverse"]["plain"]["comparisons"][k]["gain"][0],
                *(
                    out["us"][mode]["comparisons"][k]["gain"][0]
                    for mode in ("rich", "tree")
                ),
            )
            > 0
            and out["us"]["swaps"][block]["beaten"] >= 950
        )

    v = out["function"]["plain"]["comparisons"]
    res = v["combined_over_history"]
    signal = (
        min(
            res["average"][1],
            res["men"],
            res["women"],
            out["function"]["expanded"]["comparisons"]["combined_over_history"][
                "average"
            ][0],
        )
        > 0
    )
    out["criteria"] = {
        "us_clocks": passed("TC_over_T", "clocks"),
        "us_ts": passed("TC_over_C", "ts"),
        "functional": signal,
        "rule": signal
        and min(
            v[k]["average"][1] for k in ["combined_over_both", "combined_over_grim"]
        )
        > 0,
        "functional_ts": min(
            v[k]["average"][1] for k in ["combined_over_clock", "both_over_clocks"]
        )
        > 0,
    }
    return out


if __name__ == "__main__":
    import sys

    os.umask(0o077)
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
