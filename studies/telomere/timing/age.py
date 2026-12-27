"""Compare direct timing to strong local controls and examine blood age coefficients."""

import hashlib
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_timing as m

PLAN = "3a704ab0b6def8161fafa19f4d21dc34e86382310f0990f6b20012114ce5dfa0"


def holdout(x, y):
    groups = np.arange(len(y)) // 2
    out = np.empty(len(y))
    for group in np.unique(groups):
        keep = groups != group
        loss = np.zeros(len(m.GRID))
        for j in np.unique(groups[keep]):
            train = keep & (groups != j)
            val = groups == j
            loss += ((m.grid(x[train], y[train], x[val]) - y[val, None]) ** 2).mean(0)
        out[~keep] = m.grid(x[keep], y[keep], x[~keep])[:, loss.argmin()]
    return out


def compare(y, pred, pairs):
    loss = {k: ((v - y) ** 2).reshape(-1, 2).mean(1) for k, v in pred.items()}
    boot = np.random.default_rng(250).multinomial(17, np.ones(17) / 17, 10000)
    diff = np.diff(y.reshape(-1, 2)).ravel()

    def contrast(k, g):
        a, b = loss[k], loss[g]
        omit = 1 - (a.sum() - a) / (b.sum() - b)
        return {
            "gain": float(1 - a.mean() / b.mean()),
            "interval": np.quantile(1 - boot @ a / (boot @ b), [0.025, 0.975]).tolist(),
            "omit": [float(omit.min()), float(omit.max())],
        }

    return {
        "rmse": {k: float(np.sqrt(a.mean())) for k, a in loss.items()},
        "arms_correct": {
            k: int((np.diff(a.reshape(-1, 2)).ravel() * diff > 0).sum())
            for k, a in pred.items()
        },
        "gains": {k + " vs " + g: contrast(k, g) for k, g in pairs},
    }


def run(data, blood):
    if (
        hashlib.sha256(Path(__file__).with_name("AGE.md").read_bytes()).hexdigest()
        != PLAN
    ):
        raise ValueError("Age plan changed")
    structure, tracks, labels = data
    first, second, tp = [m.relative(a, a) for a in labels]
    both = (first + second) / 2
    pooled = -np.mean([val[:, ::2] for val in tracks.values()], axis=0)
    near = -(tracks["Imr90"][:, 0] + tracks["Bj"][:, 0]) / 2
    base = np.column_stack(
        [structure, np.mean([x[:, 1] for x in tracks.values()], axis=0)]
    )
    x = np.column_stack([base, blood[:, :3]])
    models = {
        "length": blood[:, :1],
        "anatomy": x,
        "regional": np.column_stack([x, near]),
    }
    target = blood[:, 3]
    forecasts = {"mean": holdout(np.zeros((34, 1)), target)}
    comparisons = []
    for key, cov in models.items():
        forecasts[key] = holdout(cov, target)
        for label, z in [("earlier", both), ("control", tp)]:
            name = label + "_" + key
            forecasts[name] = holdout(np.column_stack([cov, z]), target)
            comparisons.append((name, key))
    for label, z in [("earlier", both), ("control", tp)]:
        forecasts[label] = holdout(z[:, None], target)
        comparisons.append((label, "mean"))
    timing = {"first": first, "second": second, "copy": both, "equal": np.full(34, 0.5)}
    for k, a in [
        ("direct", base[:, :0]),
        ("pooled", pooled),
        ("near", near[:, None]),
        ("geometry", base),
        ("all", np.column_stack([base, pooled])),
    ]:
        if k != "direct":
            timing[k] = m.forecast(a, labels[:2])
        timing[k + "_prior"] = m.forecast(a, labels[:2], True)
    pr = [
        (k, g)
        for k in ("copy", "direct_prior")
        for g in ["near", "geometry", "pooled", "all", "first", "second"]
    ]
    pr.extend([(k + "_prior", k) for k in ["near", "geometry", "pooled", "all"]])
    return {
        "plan": PLAN,
        "timing": compare(tp, timing, pr),
        "age": compare(target, forecasts, comparisons),
    }
