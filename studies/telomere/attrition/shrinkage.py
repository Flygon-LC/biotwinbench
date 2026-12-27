"""Keep estimation and the descriptive outcome-fitted lower error bound separate."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_attrition import refits

from .evaluate import compare

PLAN = "5e1e491fa65bdfc0074cdcccbedac5cf79106ea18cd3eca54933815323351de2"


def oracle(deviation, target):
    best = np.clip(target @ deviation / (deviation @ deviation), 0.0, 1.0)
    return {
        "fraction": float(best),
        "rmse": float(np.sqrt(np.mean((target - best * deviation) ** 2))),
    }


def run(inputs):
    if (
        sha256(Path(__file__).with_name("SHRINKAGE.md").read_bytes()).hexdigest()
        != PLAN
    ):
        raise ValueError("Plan changed")
    seq, opt, _, _, _ = inputs
    out = {"plan": PLAN}
    for k, x, j, dt, history in [
        ("sequence", seq, 3, [11, 21.1], None),
        ("optical", opt, 1, [16], opt[:2]),
    ]:
        preds = refits(seq[:4], history)
        arms = np.flatnonzero(x[:, :, 0].min(0) > 0)
        now = x[j, :, 1]
        group = np.arange(len(now)) // 2
        center = np.array([now[(group != i // 2) & (now > 0)].mean() for i in arms])
        dev = now[arms] - center
        truth = x[j + 1 :, arms, 1]
        forecasts = {
            name: now[arms] - np.outer(dt, z[arms]) for name, z in preds.items()
        }
        drift = forecasts["shared"] - now[arms]
        base = center + drift
        forecasts["no_drift"] = forecasts["center"] - drift
        for f in (0.0, 0.5, 0.75, 1.0):
            forecasts[str(f)] = base + f * dev
        err = {name: (z - truth) ** 2 for name, z in forecasts.items()}
        out[k] = {
            "bound": [oracle(dev, y) for y in truth - base],
            "center_rmse_by_horizon": np.sqrt(err["center"].mean(1)).tolist(),
            "center_vs": {
                name: compare(err["center"], v, arms)
                for name, v in err.items()
                if name != "center"
            },
        }
    return out
