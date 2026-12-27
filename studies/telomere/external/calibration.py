"""Stress test the apparent gain under changes to prior odds."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import logit

from .evaluate import GROUPS, HERE, ev, link, load, sim

PLAN = "e81e6d9c6788e53c39d2b3553be6bf65902891f136631d3738df1b30bb9364b8"
MODES = ("raw", "odds", "match", "balanced")


def calculate(train, test):
    x = link.designs(train[:, :-1], True)
    z = link.designs(test[:, :-1], True)
    y = train[:, -1]
    t = test[:, -1]
    j = link.strongest(x["profile"], y)
    for design in [x, z]:
        design["first"] = design["profile"][:, 0:1]
        design["single"] = design["profile"][:, j : j + 1]
    logits = []
    for key, f in x.items():
        reg = sim.fit(f, y, np.ones(len(y)))
        logits.append(reg.coef[0] + ((z[key] - reg.center) / reg.scale) @ reg.coef[1:])
    logits = np.array(logits).T
    p = sim.sigmoid(logits)
    corrected = logits - logit(y.mean())
    modes = {
        "raw": p,
        "odds": sim.sigmoid(corrected + logit(t.mean())),
        "match": link.match_frequency(logits, t.mean()),
        "balanced": sim.sigmoid(corrected),
    }
    metrics = {}
    alt = 0.5 / np.where(t == 1, t.mean(), 1 - t.mean())
    for k, q in modes.items():
        loss = np.average(
            (q - t[:, None]) ** 2,
            weights=alt if k == "balanced" else np.ones(len(t)),
            axis=0,
        )
        scores = dict(zip(x, loss, strict=True))
        scores["oracle"] = 0.25 if k == "balanced" else np.var(t)
        for method, error in scores.items():
            metrics[k + " error " + method] = error
            if method != "profile":
                metrics[k + " vs " + method] = 100 * (1 - scores["profile"] / error)
        metrics[k + " joint vs amount"] = 100 * (1 - scores["joint"] / scores["amount"])
    for i, key in enumerate(x):
        metrics["auc " + key] = sim.measure(t, np.ones(len(t)), p[:, i])["auc"]
    metrics["auc difference"] = metrics["auc profile"] - metrics["auc amount"]
    return metrics


def study(a, b, index):
    values = calculate(a, b)
    rng = np.random.default_rng(7791 + index)
    draws = []
    for _ in range(2000):
        tr, te = (x[rng.integers(len(x), size=len(x))] for x in (a, b))
        if min(np.var(tr[:, -1]), np.var(te[:, -1])) == 0:
            continue
        draws.append(calculate(tr, te))
    if len(draws) < 1900:
        raise ValueError("Too few resamples")
    bounds = {
        k: np.quantile([d[k] for d in draws], [0.025, 0.975]).tolist() for k in values
    }
    passed = all(
        values[m + " vs " + k] > 5 and bounds[m + " vs " + k][0] > 0
        for m in MODES[:3]
        for k in ("amount", "square")
    )
    multi = all(
        bounds[m + " vs " + k][0] > 0 for m in MODES[:3] for k in ("first", "single")
    )
    return {
        "values": values,
        "bounds": bounds,
        "valid": len(draws),
        "amount": bool(passed),
        "specific": bool(multi and passed),
        "discrimination": bool(bounds["auc difference"][0] > 0),
    }


def run(folder):
    if sha256((HERE / "CALIBRATION.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    _, d = load(folder)
    result = {k: study(d[1 - i], d[i], i) for i, k in enumerate(GROUPS)}
    both = {
        n: all(v[n] for v in result.values())
        for n in ("amount", "specific", "discrimination")
    }
    return ev.clean({"plan": PLAN, "both": both, **result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "calibration.json"
    content = json.dumps(run(args.folder), allow_nan=False, indent=2) + "\n"
    if args.check:
        if path.read_text() != content:
            raise ValueError("Saved diagnostic changed")
        print("Calibration diagnostics reproduced.")
    else:
        path.write_text(content)
