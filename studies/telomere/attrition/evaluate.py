"""Freeze the earlier fits before scoring later, related or independent observations."""

import hashlib
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_attrition as model
from biotwinbench.simulators.telomere_timing import relative

PLAN = "d018cd722ca37aee5e4084893b6df4b0ec2dda366210736302a4e4b52a497519"


def scores(delta, elapsed, preds, mask, center=False):
    errs = {}
    for key, z in preds.items():
        residual = (delta - np.outer(elapsed, z))[:, mask]
        if center:
            residual -= residual.mean(axis=1, keepdims=True)
        errs[key] = residual**2
    arms = np.flatnonzero(mask)

    def paired(a, b):
        return compare(errs[a], errs[b], arms)

    comparisons = {k: paired(k, b) for k, b in model.CONTROL.items() if k in errs}
    for key in list(comparisons):
        comparisons[key + "_specific"] = paired(key, key + "_swap")
    for key in ["length", "proportional", "basic", "rich", "individual"]:
        if key in errs:
            comparisons[key + "_shared"] = paired(key, "shared")
    return {
        "ends": int(mask.sum()),
        "chromosomes": len(np.unique(arms // 2)),
        "rmse": {k: float(np.sqrt(e.mean())) for k, e in errs.items()},
        "versus": comparisons,
    }


def bj(seq, length, times, plot):
    predictors = {
        "short_early": -seq[0, :, 1],
        "short_final": -seq[-1, :, 1],
        "short_child": -length,
        **times,
    }

    def one(v, mask):
        x = relative(v[mask], v[mask])
        y = relative(plot[mask], plot[mask])
        use = mask[::2] & mask[1::2]
        product = (np.diff(v.reshape(-1, 2)) * np.diff(plot.reshape(-1, 2))).ravel()[
            use
        ]
        return {
            "rho": float(np.corrcoef(x, y)[0, 1]),
            "consistent": int((product > 0).sum()),
            "untied": int((product != 0).sum()),
        }

    keep = np.ones(len(plot), bool)
    trimmed = keep.copy()
    trimmed[np.argsort(plot)[-2:]] = False
    return {
        name: {"all": one(v, keep), "trim": one(v, trimmed)}
        for name, v in predictors.items()
    }


def run(inputs):
    if (
        hashlib.sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest()
        != PLAN
    ):
        raise ValueError("Plan changed")
    seq, optical, length, times, plots = inputs
    out = {"plan": PLAN}
    for key, timing in times.items():
        data = {}
        for m, name in ((1, "mean"), (2, "median")):
            estimates = model.predict(seq[:4], length, timing, metric=m)
            data[name] = scores(
                seq[3, :, m] - seq[4:, :, m],
                [11.0, 21.1],
                estimates,
                np.ones(len(length), bool),
            )
        ok = optical[:, :, 0].min(0) > 0
        for j, name, steps in ((0, "start", [28, 44]), (1, "middle", [16])):
            preds = model.predict(seq[:4], length, timing, other=optical[j])
            for centered in (False, True):
                data[name + ("_center" if centered else "")] = scores(
                    optical[j, :, 1] - optical[j + 1 :, :, 1],
                    steps,
                    preds,
                    ok,
                    centered,
                )
        out[key] = data
    out["bj"] = [bj(seq, length, times, v) for v in plots]
    return out


def compare(x, y, arms):
    groups, g = np.unique(arms // 2, return_inverse=True)
    n = len(groups)
    boot = np.random.default_rng(617343).multinomial(n, [1 / n] * n, 10000)[:, g]
    keep = np.arange(n)[:, None] != g
    gain = 1 - x.mean() / y.mean()
    h = 1 - x.mean(1) / y.mean(1)
    x, y = x.mean(0), y.mean(0)
    omit = 1 - (keep @ x) / (keep @ y)
    return {
        "gain": float(gain),
        "interval": np.quantile(1 - (boot @ x) / (boot @ y), [0.025, 0.975]).tolist(),
        "horizons": h.tolist(),
        "omit": [float(omit.min()), float(omit.max())],
    }
