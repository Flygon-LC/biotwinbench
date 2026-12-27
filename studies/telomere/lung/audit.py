"""Separate explicit calculation of the ordered-pair and risk-set point estimates."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .sources import load

HERE = Path(__file__).parent


def verify(a, b):
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)


def reference(a, kind, months=60):
    t, y = a[:, :2].T
    z = 4 * (rankdata(-a[:, 2:], axis=0) - 0.5) / len(a)
    v = z[:, 0]
    i, j = np.array(
        [
            (k, l)
            for k, x in enumerate(t)
            for l, w in enumerate(t)
            if y[k] and x <= months and x < w
        ]
    ).T

    def prob(slope, feature):
        h = np.power(slope, feature)
        return h[i] / (h[i] + h[j])

    def refit(xs, base=None, sign=False):
        d = xs[i] - xs[j]
        if sign:
            d = np.sign(d)
        if base is None:
            base = np.full(len(i), 0.5)
        estimates = []
        # Explicitly delete all training rows involving either held-out person.
        for k, (u, w) in enumerate(zip(i, j, strict=True)):
            tr = (i != u) & (j != u) & (i != w) & (j != w)
            mat = np.vstack([d[tr], np.eye(d.shape[1]) * np.sqrt(0.1 * sum(tr))])
            rhs = np.r_[1 - base[tr], np.zeros(d.shape[1])]
            slope = np.linalg.lstsq(mat, rhs, rcond=None)[0]
            estimates.append(base[k] + d[k] @ slope)
        return np.clip(estimates, 0, 1)

    main = prob(1.55, np.floor(v))
    if kind == "cells":
        out = {
            k: prob(1.55, np.floor(z[:, idx]))
            for idx, k in enumerate(["at2", "neighbor", "scar_at2", "scar_neighbor"])
        }
    elif kind == "paired":
        out = {
            "lung": main,
            "blood": prob(1.55, np.floor(z[:, 1])),
            "joint": refit(z),
            "product": refit(np.c_[z, (v - 2) * (z[:, 1] - 2)]),
            "fit_blood": refit(z[:, 1:]),
            "anchored": refit(z[:, 1:], main),
        }
    else:
        flex = np.c_[v, (v - 2) ** 2, (v - 2) ** 3]
        out = {
            "lung": main,
            "local_q": refit(np.floor(z)),
            "local": refit(z),
            "flex": refit(flex),
            "residual": refit(flex, main),
            "median": prob(2.24, (v >= 2).astype(int)),
        }
    return out, i, j, v, refit


def main(folder):
    official = json.loads((HERE / "results.json").read_text())
    follow = json.loads((HERE / "scale.json").read_text())
    for name, a in load(folder).items():
        scores, i, j, v, refit = reference(a, name)
        verify(len(i), official[name]["pairs"])
        for k, p in scores.items():
            verify(((1 - p) ** 2).mean(), official[name]["scores"][k]["error"])
            verify(
                np.mean((p > 0.5 + 1e-10) + 0.5 * (np.abs(p - 0.5) <= 1e-10)),
                official[name]["scores"][k]["concordance"],
            )
        if name != "cells":
            fixed = np.log(a[:, 2]) * np.log(0.35)
            expected = follow[name]["values"]
            for key, x in [
                ("dallas", fixed),
                ("quartile", np.floor(v) * np.log(1.55)),
                ("median", (v >= 2) * np.log(2.24)),
            ]:
                logs = []
                for ix, (time, event) in enumerate(a[:, :2]):
                    at = a[:, 0] >= time
                    if time <= 60 and event and sum(at) > 1:
                        logs.append(x[ix] - np.log(np.exp(x[at]).mean()))
                verify(np.mean(logs), expected[key + " risk"])
            for key, p in [
                ("dallas", expit(fixed[i] - fixed[j])),
                ("log_fit", refit(np.log(a[:, 2:3]) / 0.25)),
                ("order_fit", refit(a[:, 2:3], sign=True)),
            ]:
                verify(
                    100 * (1 - 4 * ((1 - p) ** 2).mean()), expected[key + " vs flat"]
                )
    print("Direct pair deletion and risk-set point estimates agree.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
