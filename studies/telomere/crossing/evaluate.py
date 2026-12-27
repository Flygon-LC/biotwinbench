"""Two-country transport with frozen refits and conditional checks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from biotwinbench.simulators.telomere_crossing import BLOCKS, SUBSETS, fit, train

from .sources import load

TESTS = {"T": ("FBT", "FB"), "F": ("FB", "B"), "B": ("FB", "F")}
MODES = ("plain", "rich", "boost")


def gain(a, b):
    return 100 * (1 - a / b)


def draw(d, n, rng):
    groups = np.unique(d[:, 12])
    if len(groups) == 1:
        return rng.integers(len(d), size=(n, len(d))).astype(np.int32)
    out = [[] for _ in range(n)]
    for group in groups:
        ids = np.flatnonzero(d[:, 12] == group)
        units = [ids[d[ids, 13] == v] for v in np.unique(d[ids, 13])]
        for row, picks in zip(
            out, rng.integers(len(units), size=(n, len(units))), strict=True
        ):
            row.extend(units[j] for j in picks)
    return [np.concatenate(row) for row in out]


def summary(y, p):
    n = y.sum()
    auc = ((rankdata(p) * y).sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    return {"mean": p.mean(), "auc": auc, "brier": np.mean((p - y) ** 2)}


def interval(v):
    return list(np.percentile(v, [2.5, 97.5]))


def compare(a, b, idx, x, y):
    loss = (a - y) ** 2
    base = (b - y) ** 2
    r = gain(loss.mean(), base.mean())
    return {
        "gain": r,
        "interval": interval([gain(loss[i].mean(), base[i].mean()) for i in idx]),
        "subgroups": {
            k: gain(loss[j].mean(), base[j].mean())
            for k, j in [
                ("under75", x[:, 0] < 75),
                ("older", x[:, 0] >= 75),
                ("men", x[:, 1] == 1),
                ("women", x[:, 1] == 0),
            ]
        },
    }


def shuffle(model, x, y, block, rng):
    bins = x[:, 0] // 5 * 2 + x[:, 1]
    groups = [np.flatnonzero(bins == b) for b in np.unique(bins)]
    cols = BLOCKS[block]
    actual = np.mean((model.risk(x) - y) ** 2)
    losses = []
    for _ in range(999):
        z = x.copy()
        for g in groups:
            z[np.ix_(g, cols)] = x[np.ix_(rng.permutation(g), cols)]
        losses.append(np.mean((model.risk(z) - y) ** 2))
    return {
        "beaten": int(np.sum(np.array(losses) > actual)),
        "median": np.median(losses),
    }


def examine(src, tgt, stress):
    rng = np.random.default_rng(345)
    x, y = tgt[:, :11], tgt[:, 11]
    res = {"n": len(y), "events": int(y.sum()), "observed": y.mean()}
    tuning = {}
    models = {}
    preds = {}
    for mode in (*MODES, "links"):
        for subset in (
            SUBSETS
            if mode == "plain"
            else (["FB", "FBT"] if mode == "links" else ["F", "B", "FB", "FBT"])
        ):
            k = mode + subset
            models[k], tuning[k] = train(src[:, :11], src[:, 11], subset, mode)
            preds[k] = models[k].risk(x)
    res["tuning"] = tuning
    res["metrics"] = {k: summary(y, p) for k, p in preds.items()}
    idx = draw(tgt, 2000, rng)
    contrasts = {
        mode + k: (mode + a, mode + b) for mode in MODES for k, (a, b) in TESTS.items()
    }
    for subset in ["FB", "FBT"]:
        for other in ["rich", "boost"]:
            contrasts["links" + subset + "-" + other] = (
                "links" + subset,
                other + subset,
            )
    contrasts["linksT"] = ("linksFBT", "linksFB")
    res["comparisons"] = {
        k: compare(preds[a], preds[b], idx, x, y) for k, (a, b) in contrasts.items()
    }
    res["pairing"] = {
        k: shuffle(models["plain" + a], x, y, k, rng) for k, (a, _) in TESTS.items()
    }
    res["stress"] = {}
    for name, t in stress.items():
        losses = {
            k: np.mean((models["plain" + k].risk(t[:, :11]) - t[:, 11]) ** 2)
            for k in SUBSETS
        }
        res["stress"][name] = {
            "n": len(t),
            **{k: gain(losses[a], losses[b]) for k, (a, b) in TESTS.items()},
        }
    reps = []
    for i, j in zip(draw(src, 200, rng), draw(tgt, 200, rng), strict=True):
        loss = {}
        for s in ["B", "F", "FB", "FBT"]:
            model = fit(src[i, :11], src[i, 11], s, "plain", tuning["plain" + s])
            loss[s] = np.mean((model.risk(x[j]) - y[j]) ** 2)
        reps.append({k: gain(loss[a], loss[b]) for k, (a, b) in TESTS.items()})
    res["refit"] = {k: interval([r[k] for r in reps]) for k in TESTS}
    return res


def evaluate(data):
    u, c, alt = data
    us = u[u[:, 0] < 85]
    cr = c[c[:, 0] < 85]
    return {
        "Costa Rica": examine(us, cr, {"age": c, "activity": alt[alt[:, 0] < 85]}),
        "United States": examine(cr, us, {"age": u}),
    }


def tidy(d):
    if isinstance(d, dict):
        return {k: tidy(v) for k, v in d.items()}
    if isinstance(d, list):
        return [tidy(v) for v in d]
    return round(float(d), 7) if isinstance(d, float) else d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = Path(__file__).with_name("results.json")
    output = (
        json.dumps(
            tidy(evaluate(load(args.folder, args.download))), allow_nan=False, indent=2
        )
        + "\n"
    )
    if args.check:
        if output != path.read_text():
            raise SystemExit("results differ")
        print("Two-country replay matched.")
    else:
        path.write_text(output)
