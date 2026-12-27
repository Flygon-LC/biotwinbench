"""Held-out association transfer, diagnostic signals and predeclared decisions."""

import json
import math

import numpy as np

from biotwinbench.simulators.telomere_fibrosis import MODELS, project, randomization

from .blocks import TRAITS
from .sources import ROOT, alt, candidates, checked

NAMES = [
    "response:zero",
    "response:background",
    "response:known",
    "plus:background",
    "dose:sign",
]


def matrix(name, trait, common=False):
    blood, rows = candidates()
    anchors = [
        (r[1], r[2])
        for r in rows
        if r[3] in ("rs2293607", "rs7705526", "rs1265164", "rs182059586", "rs35640778")
    ]
    if len(anchors) != 5:
        raise ValueError("Expected five regions")
    lung = json.loads((ROOT / (name + ".json")).read_text())["aligned"]
    keep = []
    for r in rows:
        chrom, pos, snp = r[1:4]
        if snp not in lung:
            continue
        coef, se, _f = lung[snp]
        change = 1 if name in ("fvc", "dlco") else -1
        minor = 1 if r[8] <= 0.5 else -1
        freq = min(r[8], 1 - r[8])
        vals = {
            "combined": r[10],
            "US": alt(r, blood["us"]["EUR"]),
            "PCR": alt(r, blood["uk_pcr"]),
        }
        if vals[trait] is None or common and None in vals.values():
            continue
        known = any(c == chrom and abs(pos - p) <= 1000000 for c, p in anchors)
        palindrome = set(r[4:6]) in (set("AT"), set("CG"))
        keep.append(
            (
                snp,
                minor * change * vals[trait],
                minor * coef,
                se,
                chrom,
                known,
                [freq, math.log(freq), math.log1p(r[14]), r[9]],
                palindrome,
            )
        )
    return [np.asarray(t) for t in zip(*keep, strict=True)]


def fit(panel, penalty=1):
    _snps, b, y, se, c, k, bg, _pal = panel
    pred, slopes = project(b, y, se, c, k, bg, penalty)
    loss = {j: ((a - y) / se) ** 2 for j, a in pred.items()}
    if any(e.sum() <= 0 for e in loss.values()):
        raise ValueError("Degenerate score")
    gains = {a + ":" + j: 100 * (1 - loss[a].sum() / loss[j].sum()) for a, j in MODELS}
    return pred, slopes, loss, gains


def subset(panel, include):
    part = [a[include] for a in panel]
    return {"n": int(include.sum()), "gain": fit(part)[3]}


def evaluate(panel, main=False):
    snps, b, y, se, c, k, _bg, pal = panel
    rng = np.random.default_rng(261223)
    pred, slopes, loss, gain = fit(panel)
    groups = np.unique(c)
    draw = rng.integers(len(groups), size=(10000, len(groups)))
    group_losses = {
        key: np.array([a[c == j].sum() for j in groups]) for key, a in loss.items()
    }
    intervals = {}
    deleted = {}
    for a, j in MODELS:
        u, v = group_losses[a], group_losses[j]
        arr = 100 * (1 - u[draw].sum(axis=1) / v[draw].sum(axis=1))
        intervals[a + ":" + j] = np.quantile(arr, [0.025, 0.975]).tolist()
        deleted[a + ":" + j] = float(np.min(100 * (1 - (u.sum() - u) / (v.sum() - v))))
    shuffle, check = randomization(b, y, se, c, rng)
    if not np.isclose(loss["response"].sum(), check, rtol=1e-10):
        raise ValueError("Refits disagree")
    out = {
        "n": len(y),
        "chromosomes": len(groups),
        "regions": snps[k].tolist(),
        "median_slope": float(np.median(list(slopes.values()))),
        "slope_range": [min(slopes.values()), max(slopes.values())],
        "direction_matches": int((b * y > 0).sum()),
        "shuffle_p": shuffle,
        "gain": gain,
        "paired": intervals,
        "lowest_delete": deleted,
        "normalized_mse": {j: v.mean() for j, v in loss.items()},
        "rmse": {j: np.sqrt(np.mean((v - y) ** 2)) for j, v in pred.items()},
        "no_known": subset(panel, ~k),
        "no_chr11": subset(panel, c != 11),
        "no_palindrome": subset(panel, ~pal),
        "saved_error": {
            s: float(t) for s, t in zip(snps, loss["zero"] - loss["response"])
        },
    }
    if main:
        out["unit_slope_gain"] = 100 * (
            1 - np.sum(((y - b) / se) ** 2) / loss["zero"].sum()
        )
    return out


def decision(name, a, us):
    def outside(m):
        return all(
            v > 0 for k, v in m["no_known"]["gain"].items() if k != "response:known"
        )

    def eligible(m):
        return m["n"] >= 60 and m["chromosomes"] >= 15 and m["median_slope"] > 0

    return {
        "coverage_and_slope": eligible(a) and eligible(us),
        "point_gains": min(a["gain"].values()) >= 5,
        "paired": min(v[0] for v in a["paired"].values()) > 0,
        "deletions": min(a["lowest_delete"].values()) > 0,
        "beyond_five": outside(a),
        "shuffle": a["shuffle_p"] < (0.05 if name == "susceptibility" else 0.0125),
        "US": min(us["gain"].values()) > 0 and outside(us),
    }


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        if not math.isfinite(o):
            raise ValueError("Nonfinite")
        return round(float(o), 7)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def study(name):
    checked(
        ROOT / "PLAN.md",
        "b267f22a3c88b2556f2cd97db83cd60ee0c763d488781ad6cc7a1c28e68a7d17",
    )
    out = {
        key: evaluate(matrix(name, key), name == "susceptibility")
        for key in ("combined", "PCR", "US")
    }
    out["matched"] = {}
    for key in ("combined", "PCR", "US"):
        panel = matrix(name, key, True)
        out["matched"][key] = {"n": len(panel[0]), "gain": fit(panel)[3]}
    gates = decision(name, out["combined"], out["US"])
    return clean({**out, "checks": gates, "passes": all(gates.values())})


if __name__ == "__main__":
    for name in TRAITS:
        d = study(name)
        print(
            name,
            d["combined"]["n"],
            d["combined"]["gain"],
            d["combined"]["shuffle_p"],
            d["checks"],
            flush=True,
        )
        (ROOT / (name + "_results.json")).write_text(json.dumps(d, indent=2) + "\n")
