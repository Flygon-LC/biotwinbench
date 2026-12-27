"""Held-chromosome analysis, with no participant records or rank points."""

import math
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_genetics import NAMES, observe, predict

from . import sources

ROOT = Path(__file__).resolve().parent
SEED = 260126


def rnd(v):
    return round(float(v), 7)


def arrays(panel):
    return tuple(
        np.array([r[key] for r in panel])
        for key in ("seq", "pcr", "distance", "y", "se", "chrom")
    )


def summaries(pred, y, se):
    out = {}
    for k, p in pred.items():
        out[k] = {
            "loss": rnd(np.mean(((p - y) / se) ** 2)),
            "rmse": rnd(np.mean((p - y) ** 2) ** 0.5),
            "agree": int(np.sum(p * y > 0)),
        }
    return out


def paired(loss, g, candidate="position"):
    groups = np.unique(g)
    idx = np.random.default_rng(SEED).integers(len(groups), size=(10000, len(groups)))
    totals = {k: np.array([v[g == c].sum() for c in groups]) for k, v in loss.items()}
    a = totals[candidate]
    comparisons = {}
    for k, b in totals.items():
        if k == candidate:
            continue

        def gain(x, y):
            return 100 * (1 - x / y)

        boot = gain(a[idx].sum(axis=1), b[idx].sum(axis=1))
        comparisons[k] = {
            "gain": rnd(gain(a.sum(), b.sum())),
            "interval": list(map(rnd, np.quantile(boot, [0.025, 0.975]))),
            "worst_omission": rnd(np.min(gain(a.sum() - a, b.sum() - b))),
        }
    return comparisons


def shuffled(seq, pcr, d, y, se, g, z, n=4999):
    return randomize(d < 2, z, lambda flags: observe(seq, pcr, flags), y, se, g, n)


def randomize(mark, z, proxy, y, se, g, n=4999):
    # Analytic one-slope fits for every shuffle, ignoring all training
    # contributions from the target chromosome.
    rng = np.random.default_rng(SEED + 1)
    flags = np.broadcast_to(mark, (n + 1, len(y))).copy()
    for ids in np.array_split(np.argsort(z, kind="stable"), 4):
        flags[1:, ids] = rng.permuted(flags[1:, ids], axis=1)
    x = proxy(flags) / se
    cross = x * (y / se)
    norm = x * x
    err = np.zeros(n + 1)
    for c in np.unique(g):
        test = g == c
        slope = cross[:, ~test].sum(axis=1) / norm[:, ~test].sum(axis=1)
        err += np.sum((slope[:, None] * x[:, test] - (y / se)[test]) ** 2, axis=1)
    return {
        "observed": rnd(err[0] / len(y)),
        "p": rnd(np.mean(err <= err[0] + 1e-10)),
        "null_median": rnd(np.median(err[1:]) / len(y)),
        "draws": n,
    }


def analysis(panel, primary=False):
    a = arrays(panel)
    seq, pcr, d, y, se, g = a
    near = d < 2
    pred = predict(*a)
    losses = {k: ((v - y) / se) ** 2 for k, v in pred.items()}
    res = {
        "n": len(g),
        "chromosomes": len(set(g)),
        "ends": int(near.sum()),
        "scores": summaries(pred, y, se),
        "comparisons": paired(losses, g),
        "uncalibrated": summaries(
            {
                "sequence": seq,
                "pcr": pcr,
                "average": (seq + pcr) / 2,
                "position": observe(seq, pcr, near),
            },
            y,
            se,
        ),
        "strata": {},
    }
    for label, i in (("near", near), ("far", ~near)):
        if i.any():
            res["strata"][label] = {k: rnd(v[i].mean()) for k, v in losses.items()}
    if not primary:
        return res
    res["shuffle"] = shuffled(*a, np.array([r["z"] for r in panel]))
    if res["shuffle"]["observed"] != res["scores"]["position"]["loss"]:
        raise ValueError("Shuffle score mismatch")
    res["cutoffs"] = {
        str(b): summaries(predict(*a, boundary=b, names=("position",)), y, se)[
            "position"
        ]
        for b in [1, 5]
    }
    res["refit_omit"] = {}
    for c in np.unique(g):
        sub = tuple(v[g != c] for v in a)
        alt = predict(*sub)
        err = {k: np.sum(((v - sub[3]) / sub[4]) ** 2) for k, v in alt.items()}
        res["refit_omit"][str(c)] = {
            k: rnd(100 * (1 - err["position"] / err[k])) for k in NAMES[:-1]
        }
    res["pass"] = bool(
        res["shuffle"]["p"] < 0.05
        and all(
            v["gain"] >= 5
            and v["interval"][0] > 0
            and v["worst_omission"] > 0
            and min(row[k] for row in res["refit_omit"].values()) > 0
            for k, v in res["comparisons"].items()
        )
    )
    return res


def other(panel, group):
    out = []
    for r in panel:
        y, se = r["groups"][group]
        if (
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in [y, se])
            and se > 0
        ):
            out.append(dict(r, y=y, se=se))
    return out


def study(data):
    primary, rows = sources.panel(data, "TelSeq")
    second, alt = sources.panel(data, "PC1")
    seen = {r["locus"] for r in primary}
    new = [r for r in second if r["locus"] not in seen]
    reduced = [
        r for r in primary if all(gene not in r["gene"] for gene in ["TERT", "RTEL1"])
    ]
    return {
        "orientation": data[3],
        "selection": rows,
        "pc_selection": alt,
        "primary": analysis(primary, True),
        "without_tert_rtel1": analysis(reduced),
        "pc1": analysis(second),
        "pc1_distinct": analysis(new),
        "shared_loci": len(second) - len(new),
        "uk_checks": {k: analysis(other(primary, k)) for k in sources.GROUPS},
    }


def influence(data):
    """Exploratory influence diagnostic selected after the primary failure."""
    panel, _ = sources.panel(data, "TelSeq")
    a = arrays(panel)
    pred = predict(*a)
    loss = ((pred["position"] - a[3]) / a[4]) ** 2
    i = int(np.argmax(loss))
    if panel[i]["gene"] != "DOC2B":
        raise ValueError("Unexpected influential region")
    return {
        "region": panel[i]["gene"],
        "share": rnd(loss[i] / loss.sum()),
        "without": analysis(panel[:i] + panel[i + 1 :]),
    }
