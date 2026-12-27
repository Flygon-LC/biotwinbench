"""Test reliability weighting and disjoint contrast transfer."""

import json
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_profiles import (
    covariance,
    opposing,
    reliability,
    weights,
)

from .evaluate import gain
from .sources import load


def loss(cov, d):
    x = d[..., :4]
    _, r = reliability(cov)
    t, m, var = opposing(cov)
    losses = {}
    for k, b in [
        ("reliability", r),
        ("profile", weights(cov)[..., :4, :4]),
        ("exact", weights(cov, 0)[..., :4, :4]),
        ("mean", (1 - np.eye(4)) / 3),
    ]:
        losses[k] = np.square(x - x @ b.swapaxes(-2, -1)).mean(axis=(-2, -1))
    for k, b in [("zero", t), ("contrast", m)]:
        losses[k] = (np.square(x @ b.swapaxes(-2, -1)) / var[..., None, :]).mean(
            axis=(-2, -1)
        )
    return losses


def analyze(sheets, delta, clean, allages, n=5000):
    cov = covariance(*sheets)
    raw, r = reliability(cov)
    t, _, _ = opposing(cov)
    x = delta[:, :4]
    y = x @ t.T
    mean_err = (y - y.mean(0)) * (len(y) / (len(y) - 1))

    def calc(c, d, e):
        v = loss(c, d)
        var = opposing(c)[2]
        v["fitted"] = (e**2 / var[..., None, :]).mean(axis=(-2, -1))
        return {
            f"{a}_over_{b}": gain(v[a], v[b])
            for a, b in [
                ("reliability", "mean"),
                ("profile", "reliability"),
                ("exact", "reliability"),
                ("contrast", "zero"),
                ("contrast", "fitted"),
            ]
        }

    v = loss(cov, delta)
    observed = calc(cov, delta, mean_err)
    rng = np.random.default_rng(62149)
    draws = {k: [] for k in observed}
    for start in range(0, n, 100):
        size = min(n - start, 100)
        c = covariance(*(s[rng.integers(len(s), size=(size, len(s)))] for s in sheets))
        idx = rng.integers(len(delta), size=(size, len(delta)))
        scores = calc(c, delta[idx], mean_err[idx])
        for k, value in scores.items():
            draws[k].extend(value)
    intervals = {
        k: [float(value), *np.percentile(draws[k], [2.5, 97.5]).tolist()]
        for k, value in observed.items()
    }

    def check(c, d):
        errors = loss(c, d)
        return [
            float(gain(errors[a], errors[b]))
            for a, b in [
                ("reliability", "mean"),
                ("profile", "reliability"),
                ("contrast", "zero"),
            ]
        ]

    def corr(c):
        z = t @ c[:4, :4] @ t.T
        s = np.sqrt(z.diagonal())
        return (z / (s[:, None] * s[None, :])).diagonal(3).tolist()

    reloss = [
        np.square(x - x @ r[list(p)][:, list(p)].T).mean()
        for p in permutations(range(4))
    ]
    return {
        "raw_variance": raw.tolist(),
        "rmse": float(np.sqrt(v["reliability"])),
        "fraction": float((v["mean"] - v["reliability"]) / (v["mean"] - v["profile"])),
        "rank": int(np.sum(np.array(reloss) <= reloss[0] + 1e-12)),
        "gains": intervals,
        "draws": n,
        "healthy_r": corr(cov),
        "external_r": corr(covariance(delta)),
        "sensitivity": [
            "reliability_over_mean",
            "profile_over_reliability",
            "contrast_over_zero",
        ],
        "fresh": check(covariance(sheets[0]), delta),
        "frozen": check(covariance(sheets[1]), delta),
        "ages": check(covariance(*allages), delta),
        "clean": check(cov, delta[clean]),
        "passed": all(
            intervals[k][1] > 0
            for k in (
                "profile_over_reliability",
                "contrast_over_zero",
                "contrast_over_fitted",
            )
        ),
    }


def run(folder):
    from studies.telomere.hematology.sources import load as blood

    if (
        sha256(Path(__file__).with_name("SPECIFICITY.md").read_bytes()).hexdigest()
        != "35cdbd9539857498526eb668dcab52c90168ed794135b5ee9aa2426a893409dd"
    ):
        raise ValueError("specificity plan changed")
    allages = []
    for x, _ in blood(folder).values():
        a = x[:, [2, 3, 4, 6, 1]]
        allages.append(a[np.isfinite(a).all(1)])
    return analyze(*load(folder), allages)


if __name__ == "__main__":
    import sys

    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
