"""Rebuild aggregate error curves and paired uncertainty from public measurements."""

import json
from hashlib import sha256

import numpy as np

from biotwinbench.simulators.telomere_paternal import (
    HALF,
    SOURCE_SE,
    curve,
    precision,
    predict_errors,
)

from .sources import DIGEST, HERE, source

PLAN = "12d5e03d05ef3f8d8e955b1a6837b63c76f35c969b9c071a5513b3ace15d83d6"
PRIMARY = ["midpoint", "swap", "free", "newborn"]


def scores(rows, counts):
    out, unit = predict_errors(rows, counts)
    return (
        {k: (counts * v**2).sum(1) / counts.sum(1) for k, v in out.items()},
        out,
        unit,
    )


def wins(mse):
    return {k: 100 * (1 - mse["sperm"] / val) for k, val in mse.items() if k != "sperm"}


def summary(rows):
    n = len(rows)
    mse, e, u = scores(rows, np.ones((1, n)))
    gains = wins(mse)
    result = {
        "n": n,
        "rmse": {k: np.sqrt(val[0]) for k, val in mse.items()},
        "mae": {k: np.mean(abs(val)) for k, val in e.items()},
        "gains": {k: g[0] for k, g in gains.items()},
        "curve": curve(e["midpoint"], u),
        "precision": precision(rows),
    }
    sensitive = []
    for k in [HALF - 2 * SOURCE_SE, HALF + 2 * SOURCE_SE]:
        s = {
            **mse,
            "sperm": np.mean((e["midpoint"] - k * u) ** 2),
            "swap": np.mean((e["midpoint"] + k * u) ** 2),
        }
        sensitive.append(
            {"k": k, **{key: float(np.ravel(v)[0]) for key, v in wins(s).items()}}
        )
    result["source"] = sensitive
    return result


def build(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    rows, flag = source(folder, download)
    a = summary(rows)
    b = summary(rows[~flag])
    n = len(rows)
    delete = wins(scores(rows, 1 - np.eye(n))[0])
    rng = np.random.default_rng(520057)
    boot = [
        wins(scores(rows, rng.multinomial(n, np.ones(n) / n, size=100))[0])
        for _ in range(50)
    ]
    a["ranges"] = {
        k: np.percentile(np.concatenate([s[k] for s in boot]), [2.5, 97.5]).tolist()
        for k in delete
    }
    a["deletions"] = {k: [min(v), max(v)] for k, v in delete.items()}
    passed = all(
        a["gains"][k] >= 1
        and a["ranges"][k][0] > 0
        and min(a["deletions"][k]) > 0
        and b["gains"][k] > 0
        and all(s[k] > 0 for s in a["source"])
        for k in PRIMARY
    )
    return {"plan": PLAN, "source": DIGEST, "main": a, "trimmed": b, "passed": passed}


def emit(value):
    return (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            allow_nan=False,
            default=float,
            ensure_ascii=False,
            skipkeys=False,
        )
        + "\n"
    )


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(float(obj), 8) if isinstance(obj, (float, np.floating)) else obj
