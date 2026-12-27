"""Optimal hindsight bounds on paired error from monotone or linear functions."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .portability import HERE, clean, gain, observations
from .sources import verify

PLAN = "497138edd9a8e17e90bc3a3cdcbbf4debe0ae206f26b2a51c158f573bcf30f16"


def increasing(x, y):
    """Exact minimum lower sets with a residual check on every feasible cut."""
    n = len(y)
    if not 1 <= n <= 16 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("requires 1 to 16 finite observations")
    order = np.all(x[:, None, :] <= x[None, :, :], axis=2)
    bits = 1 << np.arange(n)
    subsets = np.arange(1, 1 << n)
    for j, required in enumerate(bits @ order):
        subsets = subsets[
            ((subsets & bits[j]) == 0) | ((subsets & required) == required)
        ]
    lower = (subsets[:, None] & bits) != 0
    live = np.ones(n, dtype=bool)
    pred = np.empty(n)
    while live.any():
        pool = lower & live
        pool = pool[pool.any(1)]
        averages = (pool @ y) / pool.sum(1)
        best = pool[averages.argmin()]
        pred[best] = averages.min()
        live[best] = False
    residual = y - pred
    if (
        np.max((pred[:, None] - pred[None, :])[order]) > 1e-8
        or np.min(lower @ residual) < -1e-8
        or abs(residual @ pred) > 1e-8
        or abs(residual.sum()) > 1e-8
    ):
        raise ArithmeticError("isotonic certificate failed")
    return pred


def line(x, y):
    a = np.column_stack((np.ones(len(y)), x))
    return a @ np.linalg.lstsq(a, y, rcond=None)[0]


def compromise(a, b):
    if a <= 0 or b <= 0:
        return (0.0, 0.0)
    return 2 * a * b / (a + b), 4 * a * b / (a + b) ** 2


def scores(age, x, ta, y):
    inputs = np.column_stack((x, ta))
    predictions = {
        "zero": np.zeros_like(y),
        "age": -0.2 * age,
        "line": line(x, y),
        "plane": line(inputs, y),
        "length": increasing(x[:, None], y),
        "activity": increasing(ta[:, None], y),
        "both": increasing(inputs, y),
    }
    return {
        k: 2 * len(y) / (len(y) - 1) * np.var(y - pred)
        for k, pred in predictions.items()
    }


def report(folder, p):
    age, _, _, x, ta, y = observations(folder, p)
    m = scores(age, x, ta, y)
    n = len(y)
    sub = [scores(*(np.delete(v, i) for v in (age, x, ta, y))) for i in range(n)]
    rng = np.random.default_rng(812942)
    idx = rng.integers(0, n, (10000, n))
    dx = x[idx] - x[idx].mean(1, keepdims=True)
    dy = y[idx] - y[idx].mean(1, keepdims=True)
    b = (dx * dy).sum(1) / (dx**2).sum(1)
    age_gain = gain(np.var(y[idx], axis=1), np.var((y + 0.2 * age)[idx], axis=1))
    slope = np.cov(x, y, ddof=0)[0, 1] / x.var()
    common, fraction = compromise(10, slope)
    return {
        "pair_mse": m,
        "best_shared_slope": common,
        "fraction": fraction,
        "slope_interval": np.percentile(b, [2.5, 97.5]),
        "age_gain_pct": gain(m["zero"], m["age"]),
        "age_gain_interval": np.percentile(age_gain, [2.5, 97.5]),
        "omit_mse_minus_age_range": {
            k: np.percentile([v[k] - v["age"] for v in sub], [0, 100])
            for k in m
            if k != "age"
        },
        "omit_age_wins": {
            k: sum(int(v[k] > v["age"]) for v in sub) for k in m if k != "age"
        },
    }


def run(cache):
    if sha256((HERE / "BOUND.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("plan")
    root = verify(cache)
    return clean(
        {"plan": PLAN, "disc": report(root, "P1"), "disc_later": report(root, "P3")}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run(args.cache)
    if args.check:
        if data != json.loads((HERE / "bound.json").read_text()):
            raise ValueError("bound differs")
        print("All hindsight bounds reproduced.")
    else:
        print(json.dumps(data, allow_nan=False, indent=2))
