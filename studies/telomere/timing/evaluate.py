"""Aggregate ordinal error with paired chromosome blocks."""

import hashlib
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_timing as m

PLAN = "2895690fe9e7f23f2acad528b14b64e9280df88d9e0eecc3cbe0ebc11d4f5760"


def run(inputs):
    if (
        hashlib.sha256(Path(__file__).with_name("PLAN.md").read_bytes()).hexdigest()
        != PLAN
    ):
        raise ValueError("Plan changed")
    x, t, y = inputs
    p = m.predictions(x, t, y[:2])
    return score(p, y[2])


def score(p, observed):
    target = m.relative(observed, observed)
    direction = np.diff(target.reshape(-1, 2), axis=1).ravel()
    res = {}
    errors = {}
    for k, v in p.items():
        prediction = m.relative(v, v)
        diff = np.diff(v.reshape(-1, 2), axis=1).ravel()
        e = (target - v) ** 2
        errors[k] = e.reshape(-1, 2).mean(1)
        delta = (
            ((target - v.reshape(-1, 2)[:, ::-1].ravel()) ** 2 - e)
            .reshape(-1, 2)
            .mean(1)
        )
        signs = np.arange(2 ** len(delta))[:, None] >> np.arange(len(delta)) & 1
        res[k] = {
            "rmse": float(np.sqrt(e.mean())),
            "order": float(np.corrcoef(prediction, target)[0, 1])
            if prediction.std()
            else None,
            "correct": int((direction * diff > 0).sum()),
            "permutation": float(((signs @ delta) <= 1e-12).mean()),
        }
    boot = np.random.default_rng(781).multinomial(
        len(direction), np.ones(len(direction)) / len(direction), size=10000
    )
    results = {}
    for name, controls in [
        ("linked", ["equal", "structure", "opposite", "far", "others", "band0"]),
        ("joint", ["others"]),
        ("band0", ["equal", "structure", "band1", "band2", "band3"]),
        ("prior_linked", ["prior", "copy", "prior_structure"]),
        ("copy", ["equal", "structure", "linked"]),
    ]:
        for control in controls:
            a, b = errors[name], errors[control]
            omit = 1 - (a.sum() - a) / (b.sum() - b)
            results[name + " vs " + control] = {
                "gain": float(1 - a.mean() / b.mean()),
                "interval": np.quantile(
                    1 - boot @ a / (boot @ b), [0.025, 0.975]
                ).tolist(),
                "omit": [float(omit.min()), float(omit.max())],
                "better": int((a < b).sum()),
            }
    return {
        "plan": PLAN,
        "arms": len(target),
        "direction_n": int((direction != 0).sum()),
        "models": res,
        "comparisons": results,
    }
