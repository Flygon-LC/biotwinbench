"""Compare with hindsight fits in a specified finite-dimensional span."""

import json
import os
from hashlib import sha256

import numpy as np

from biotwinbench.simulators import telomere_renew as model

from .evaluate import gain, interval
from .sources import HERE, read

PLAN = "4fb2e704fe3039a91fce326bed7ff2f04b525ff94027eb1d67e32831d5a189c2"


def oracle(x, y):
    a = x - x.mean(0)
    v = y - y.mean()
    scale = a.std(0)
    scale[scale < 1e-10] = 1
    a = a / scale
    coef, _, rank, _ = np.linalg.lstsq(a, v, rcond=1e-11)
    return float(np.mean((v - a @ coef) ** 2)), int(rank) + 1


def designs(x, z):
    common = x[:, :3]
    q = model.expand(common)
    ranks = np.column_stack([model.ranks(v) for v in common.T])
    values = {
        "linear": common,
        "quadratic": q,
        "union": np.column_stack((q, model.expand(ranks))),
        "flag": np.column_stack((common, z > 0)),
        "only": z[:, None],
        "mean": np.zeros((len(x), 1)),
    }
    if x.shape[1] > 3:
        values["all"] = x
    return values


def calculate(a, b, seed):
    rng = np.random.default_rng(seed + 700)
    n, m = len(a["y"]), len(b["y"])
    fold = model.partition(n, seed)
    src, dest = [np.column_stack((d["x"][:, :3], d["z"])) for d in (a, b)]
    gains = {}
    out = {}
    for t in range(1001):
        i, j = (
            (rng.integers(n, size=n), rng.integers(m, size=m))
            if t
            else (np.arange(n), np.arange(m))
        )
        y = b["y"][j]
        pred = model.predict(src[i], a["y"][i], dest[j], fold[i])
        mse = model.expected_error(pred - y, 10)
        for k, x in designs(b["x"][j], b["z"][j]).items():
            loss, rank = oracle(x, y)
            if not t:
                out[k] = {"mse": loss, "rank": rank}
                gains[k] = []
                out[k]["firstBetter"] = next(
                    (
                        u
                        for u in range(1, m)
                        if model.expected_error(pred - y, u) < loss
                    ),
                    None,
                )
            gains[k].append(gain(mse, loss))
        if not t:
            real = mse
    for k, v in gains.items():
        out[k]["gain"] = interval(v[0], v[1:])
    return {"mse": real, "fits": out}


def run(folder, download=False):
    if sha256((HERE / "CEILING.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Ceiling plan changed")
    data, _ = read(folder, download)
    results = {}
    for i, (a, b) in enumerate(
        [("spain", "uk"), ("uk", "spain"), ("spain", "germany"), ("uk", "germany")]
    ):
        results[a + "_" + b] = calculate(data[a], data[b], 5720 + i)
    passed = all(
        results[k]["fits"][c]["gain"][1] > 0
        for c in ("linear", "quadratic")
        for k in ("spain_uk", "uk_spain")
    )
    return {"plan": PLAN, "tests": results, "cll": passed}


if __name__ == "__main__":
    print(json.dumps(run(os.environ["RENEW_DATA"]), indent=2, allow_nan=False))
