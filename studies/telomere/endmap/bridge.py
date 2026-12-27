"""Two-way refits with the other healthy imaging map available."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_endmap import (
    consensus,
    percentiles,
    rank_forecast,
)
from studies.telomere.inheritance.evaluate import clean

from .imaging import tissue
from .paired import rank
from .sources import ARMS, HERE
from .transfer import load

PLAN = "2c340075c64ad9524ef1c6071abc1c91c4841ef7adec1812cd60b66b54952ca7"


def prediction(a, ids, y, other, fixed):
    chrom = ids // 2
    target = np.array(
        [
            percentiles(y[chrom != k], np.array([x]))[0]
            for x, k in zip(y, chrom, strict=True)
        ]
    )
    pred = {"copy": rank(other), "fixed": fixed, "flat": np.full(len(y), 0.5)}
    for degree in [False, True]:
        suffix = "2" if degree else ""
        baseline = np.c_[a, rank(other)]
        pred["imaging" + suffix] = rank_forecast(baseline, y, chrom, degree)
        pred["both" + suffix] = rank_forecast(np.c_[baseline, fixed], y, chrom, degree)
    return target, pred


def compare(err, w):
    scores = {}
    pairs = [("fixed", k) for k in err if k != "fixed"] + [
        ("both", "imaging"),
        ("both2", "imaging2"),
    ]
    for k, l in pairs:
        a, b = err[k], err[l]
        scores[k + "_vs_" + l] = {
            "gain": 100 * (1 - a.sum() / b.sum()),
            "paired": np.percentile(
                100 * (1 - (w @ a) / (w @ b)), [2.5, 97.5]
            ).tolist(),
        }
    return {"mse": {k: v.mean() for k, v in err.items()}, "compare": scores}


def contrast(ids, fixed, first, second):
    pairs = [
        (i, int(np.where(ids == j + 1)[0][0]))
        for i, j in enumerate(ids)
        if j % 2 == 0 and j + 1 in ids
    ]
    p, q = np.array(pairs).T

    def diff(x):
        return x[p] - x[q]

    x = diff(fixed)
    results = {}
    obs = []
    for name, y, z in [("healthy", first, second), ("wise", second, first)]:
        delta = diff(rank(y))
        obs.append(delta)
        keep = delta != 0

        def hits(v, keep=keep, delta=delta):
            return np.sum((v[keep] * delta[keep] > 0) + 0.5 * (v[keep] == 0))

        opp = (x > 0) & keep
        results[name] = {
            "n": int(keep.sum()),
            "correct": hits(x),
            "always_p": hits(-np.ones_like(x)),
            "other": hits(diff(rank(z))),
            "q_correct": int((delta[opp] > 0).sum()),
            "q_calls": int(opp.sum()),
        }
    d = x * np.mean(obs, axis=0)
    signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    results["permutation"] = np.mean(signs @ d >= d.sum() - 1e-12)
    results["pairs"] = [
        [ARMS[i][3:-1], xp, yp, zp]
        for i, xp, yp, zp in zip(ids[p], x, *obs, strict=True)
    ]
    return results


def study(folder):
    if sha256((HERE / "IMAGING.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    a, r, ids, sets = load(folder)
    fixed = consensus(np.stack([rank(z) for z in r.T], axis=1))
    first = tissue(folder, False)[0, ids]
    second = sets["fish"][0]
    m, indices = np.unique(ids // 2, return_inverse=True)
    w = np.random.default_rng(5297).multinomial(
        len(m), np.full(len(m), 1 / len(m)), size=10000
    )[:, indices]
    out = {}
    err = []
    for name, y, z in [("healthy", first, second), ("wise", second, first)]:
        target, pred = prediction(a, ids, y, z, fixed)
        err.append({k: (v - target) ** 2 for k, v in pred.items()})
        out[name] = compare(err[-1], w)
        out[name]["display"] = [
            [ARMS[i][3:], f, t, b]
            for i, f, t, b in zip(ids, fixed, target, pred["imaging"], strict=True)
        ]
    out["pooled"] = compare({k: (v + err[1][k]) / 2 for k, v in err[0].items()}, w)
    c = contrast(ids, fixed, first, second)
    tests = ["both_vs_imaging", "both2_vs_imaging2"]
    passed = (
        c["permutation"] < 0.05
        and all(
            out[k]["compare"][test]["gain"] > 0
            for k in ("healthy", "wise")
            for test in tests
        )
        and all(out["pooled"]["compare"][test]["paired"][0] > 0 for test in tests)
    )
    return {"plan": PLAN, "passed": passed, "results": out, "contrast": c}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    o = p.parse_args()
    body = json.dumps(clean(study(o.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "bridge.json"
    if o.check:
        if body != path.read_text():
            raise SystemExit("Imaging refits changed")
        print("Imaging refits match.")
    else:
        path.write_text(body)
