"""Statistical checks. The independent units are studies, not points on a graph."""

import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_redistribution import (
    Distribution,
    cdf,
    locations,
    population_mean,
)

from .sources import HERE, density

PLAN = "29bc7a9282fa7a1eb508572495af978e3043689f2615c9da6ab931bc32b27b43"
Z = np.arange(5, 121) / 10


def annual(model, means, y):
    a, b = means
    result = {}
    for k, d in model.changes(a, b, Z).items():
        err = (d - y) * 100
        result[k] = {
            "full_mse": float(np.mean(err**2)),
            "short_mse": float(np.mean(err[Z <= 3] ** 2)),
            "below_3": float(100 * d[Z == 3].item()),
        }
    return result


def evaluate(q, y, loss, se, tables):
    model = Distribution(q)
    forecasts = {}
    for age in (51, 60, 69):
        means = [population_mean(age), population_mean(age + 1)]
        forecasts[str(age)] = annual(model, means, y)
    for name, d in [("given", loss), ("smaller", loss - se), ("larger", loss + se)]:
        forecasts[name] = annual(model, [3.97 + d / 2, 3.97 - d / 2], y)
    for key, (a, b, z, obs) in tables.items():
        preds = model.changes(a, b, np.asarray(z))
        forecasts[key] = {
            "observed": [100 * val for val in obs],
            **{k: (100 * v).tolist() for k, v in preds.items()},
        }
    return forecasts


def run(inputs):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    image, (x, v, loss, se), tables = inputs
    y = np.interp(Z, x, v)
    out = {
        "plan": PLAN,
        "annual": {
            "observed_kb": float(loss),
            "bar_kb": float(se),
            "integral_kb": float(np.sum(np.diff(x) * (v[:-1] + v[1:]) / 2)),
            "age_predicted_kb": float(population_mean(60) - population_mean(61)),
            "observed_3": float(y[Z == 3].item() * 100),
        },
    }
    for tol in [45, 32, 60]:
        axis, mass, checks = density(image, tol)
        q = locations(axis, mass)
        out[str(tol)] = {
            "curves": checks,
            "means": q.mean(1).tolist(),
            "results": evaluate(q, y, loss, se, tables),
        }
        if tol != 45:
            continue
        out["omit"] = [
            evaluate(np.delete(q, i, 0), y, loss, se, tables) for i in range(4)
        ]
        younger = Distribution(q[:3])
        pred = younger.changes(q[2].mean(), q[3].mean(), Z)
        observed = cdf(q[3], Z) - cdf(q[2], Z)
        out["older_difference_mse"] = {
            k: float(np.mean(((a - observed) * 100) ** 2)) for k, a in pred.items()
        }
    return out


def summary(out):
    print(out["annual"])
    r = out["45"]["results"]
    for group in ("60", "given"):
        print(group)
        for k, b in r[group].items():
            print(k, *[round(v, 4) for v in b.values()])
    for group in ("transplant", "disorder"):
        print(group, {k: [round(n, 2) for n in v] for k, v in r[group].items()})
    print("older", out["older_difference_mse"])


if __name__ == "__main__":
    summary(json.loads((HERE / "results.json").read_text()))
