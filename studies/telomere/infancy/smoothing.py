"""Predict between-child differences without relying on a shared age trend."""

import argparse
import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_infancy import slope
from studies.telomere.recovery.evaluate import clean

from .evaluate import HERE
from .sources import load, pilot

PLAN = "7d79bd2a3a05935b543b3ec853addf55afd9efd614016054a880df8cd5d1c327"


def refit(x, y, i, j, penalty=0.0):
    train = np.delete(x, [i, j], axis=0)
    out = np.delete(y, [i, j])
    sd = train.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    z = (train - train.mean(0)) / sd
    if penalty:
        w = np.linalg.solve(
            z.T @ z + len(out) * penalty * np.eye(x.shape[1]), z.T @ (out - out.mean())
        )
    else:
        w = np.linalg.lstsq(z, out - out.mean(), rcond=None)[0]
    return ((x[i] - x[j]) / sd) @ w


def study(t, b):
    n = len(t)
    if t.shape != (n, 3) or n < 5 or not np.isfinite(t).all() or not 0 < b < 1:
        raise ValueError("Check visits and slope")
    a, v, y = t.T
    i, j = np.triu_indices(n, 1)
    alpha = 2 * b / (1 + b)

    def residual(p):
        return (p - y)[i] - (p - y)[j]

    loss = {
        k: residual(p) ** 2
        for k, p in {
            "group": 0,
            "first": a,
            "last": v,
            "average": (a + v) / 2,
            "trend": 2 * v - a,
            "previous": b * v,
            "smooth": alpha * (a + v) / 2,
        }.items()
    }
    for k, x, r in [
        ("ols_last", t[:, 1:2], 0),
        ("ols_both", t[:, :2], 0),
        ("ridge", t[:, :2], 0.1),
    ]:
        pred = np.array([refit(x, y, l, h, r) for l, h in zip(i, j)])
        loss[k] = (pred - (y[i] - y[j])) ** 2
    rng = np.random.default_rng(39982 + n)
    multiplicity = rng.multinomial(n, np.ones(n) / n, size=10000)
    w = multiplicity[:, i] * multiplicity[:, j]
    omit = (np.arange(n)[:, None] != i) & (np.arange(n)[:, None] != j)
    target = loss["smooth"]

    def compare(e):
        mass = w @ e
        kept = mass > 0
        gains = 100 * (1 - (w[kept] @ target) / mass[kept])
        return {
            "mse": e.mean(),
            "gain": 100 * (1 - target.mean() / e.mean()),
            "interval": np.quantile(gains, [0.025, 0.975]).tolist(),
            "kept": int(kept.sum()),
            "worst_delete": 100 * (1 - np.max((omit @ target) / (omit @ e))),
        }

    against = {k: compare(e) for k, e in loss.items() if k != "smooth"}
    perm = rng.permuted(np.tile(a, (999, 1)), axis=1)
    e = alpha * (perm + v) / 2 - y
    worse = np.mean(np.mean((e[:, i] - e[:, j]) ** 2, axis=1) > target.mean() + 1e-13)
    passed = worse >= 0.95 and all(
        against[k]["interval"][0] > 0
        for k in ["previous", "group", "ols_last", "ols_both", "ridge"]
    )
    return {
        "n": n,
        "alpha": alpha,
        "mse": target.mean(),
        "against": against,
        "shuffle_worse": worse,
        "passed": bool(passed),
    }


def analyze(folder):
    data, _, dev, _ = load(folder)
    t = data["preterm"][1]
    b = slope(dev)
    return {
        "plan": PLAN,
        "edinburgh": study(t[np.isfinite(t).all(1)], b),
        "nicu": study(np.log(pilot(folder, all_visits=True)), b),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if sha256((HERE / "SMOOTH.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    text = json.dumps(clean(analyze(args.folder)), indent=2, allow_nan=False) + "\n"
    if args.check:
        if (HERE / "smoothing.json").read_text() != text:
            raise SystemExit("Pairwise check mismatch")
        print("Repeated measurement check matched.")
    else:
        print(text, end="")
