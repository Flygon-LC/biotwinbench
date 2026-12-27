"""Reconstruct family point estimates without importing the simulator or its fold code."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .sources import families

HERE = Path(__file__).resolve().parent


def ranks(train, table):
    probs = []
    for x in table.T:
        diff = x[:, None] - x[train]
        fraction = ((diff > 0).sum(1) + 0.5 * (diff == 0).sum(1)) / len(train)
        probs.append(norm.ppf(fraction.clip(0.5 / len(train), 1 - 0.5 / len(train))))
    return np.array(probs).T


def estimate(source, target, raw):
    def solve(a, y, train):
        z = y if raw else ranks(train, y)
        ybar = z[train].mean(0)
        scale = z[train].std(0) if raw else np.ones(3)
        design = a - a[train].mean(0)
        reg = design @ np.linalg.pinv(design[train]) @ (z[train] - ybar) + ybar
        return (z - reg) / scale, reg[:, 0], scale[0]

    e, _, _ = solve(*source, np.arange(len(source[0])))
    b = (e[:, 0] @ e[:, 1]) / (e[:, 1] @ e[:, 1])
    ages, y = target
    n = len(y)
    total = np.zeros(5)
    for s in range(473810, 473820):
        order = np.random.default_rng(s).permutation(n)
        for j in range(5):
            tr = np.where(order % 5 != j)[0]
            ix = np.where(order % 5 == j)[0]
            r, offset, unit = solve(ages, y, tr)
            residual = r[ix, 0] - b * r[ix, 1]
            q1, mid, q3 = np.percentile(y[tr, 0], [25, 50, 75])
            decoded = mid + (offset[ix] + b * r[ix, 1]) * ((q3 - q1) / 1.349)
            err = np.clip(decoded, y[tr, 0].min(), y[tr, 0].max()) - y[ix, 0]
            total += np.array(
                [
                    (r[ix, 0] ** 2).sum() * unit**2,
                    (residual**2).sum() * unit**2,
                    abs(err).sum(),
                    (err**2).sum(),
                    len(ix),
                ]
            )
    return total[:4] / total[4]


def audit(folder):
    groups = families(folder)
    family = json.loads((HERE / "family.json").read_text())
    units = json.loads((HERE / "units.json").read_text())
    for key in groups:
        other = groups["us" if key == "cn" else "cn"]
        for mode in ("raw", "rank"):
            x = estimate(other, groups[key], mode == "raw")
            d = family[key][mode]["loss"]
            np.testing.assert_allclose(
                x[:2], [d["age"], d["imported"]], atol=5.1e-8, rtol=1e-11
            )
            if mode == "rank" and key in units:
                np.testing.assert_allclose(
                    x[2:],
                    [units[key][k]["loss"]["imported"] for k in ["mae", "mse"]],
                    atol=5.1e-8,
                    rtol=1e-11,
                )
    print("Second solver matched all 16 family loss checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    audit(p.parse_args().folder)
