"""Exploratory, after scoring. Is the other pressure from the SAME cuff doing the work?"""

import json
import sys

import numpy as np

from analyze import clusters, interval, verify_values
from physiology import load, products, ridge
from replay import read
from round_rules import ROOT


def design(data, ind):
    # Same available target history in both fits. Also share the other
    # warm-up measures so only the opposite sensor's exercise readings differ.
    demo, h = data[:2]
    base = np.column_stack((demo, h[:, 0]))
    extras = [1, 2] if ind == 0 else [0]
    full = np.column_stack((base, h[:, 1:, extras].reshape(len(h), -1)))
    return base, full


def check(path):
    train, src = load(path, 1999)
    verify_values(src, read("development.json")["source"])
    output = []
    rng = np.random.default_rng(20261225)
    for row in read("holdout.json"):
        y = row["cycle"]
        test, src = load(path, y)
        verify_values(src, row["source"])
        er = []
        for i in range(3):
            models = []
            for x, t in zip(design(train, i), design(test, i), strict=True):
                models.append(ridge(x, train[2][:, :, i], t) - test[2][:, :, i])
            er.append(np.stack(models, axis=-1))
        e = np.stack(er, axis=1)
        c = products(e)
        draws = clusters(e, test[3], rng)
        out = {"year": y}
        for name, idx in [
            ("pressure_to_pulse", [0]),
            ("pulse_to_pressure", [1, 2]),
            ("pulse_to_systolic", [1]),
            ("pulse_to_diastolic", [2]),
        ]:
            cell = 1 - draws[..., 1, 1] / draws[..., 0, 0]
            ratio = cell[:, idx, :].mean((1, 2))
            assert ratio.shape == (len(draws),)
            out[name] = {
                "percent": 100 * float((1 - c[idx, :, 1, 1] / c[idx, :, 0, 0]).mean()),
                "interval": interval(100 * ratio),
            }
        out["rmse"] = np.sqrt(c.diagonal(axis1=-2, axis2=-1)).tolist()
        output.append(out)
    return output


if __name__ == "__main__":
    result = check(sys.argv[1])
    out = ROOT / "sensor.json"
    if out.exists():
        verify_values(result, read(out.name))
    else:
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for r in result:
        for k, v in r.items():
            if isinstance(v, dict):
                print(
                    r["year"], k, *(round(t, 3) for t in [v["percent"], *v["interval"]])
                )
