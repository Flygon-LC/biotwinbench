"""Run the timed test, secondary checks and participant-level resampling."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_lung as sim

from .sources import load

HERE = Path(__file__).parent
PLAN = "591059dbdb6760ba75db29692aa5dcd0f767fab7dc0d75854bcf32f88f6ce2b5"
COMPARISONS = {
    "lung": [
        ("lung", k)
        for k in ("flat", "local_q", "local", "flex", "residual", "median", "smooth")
    ]
    + [
        (k, "flat")
        for k in (
            "low",
            "high",
            "reverse",
            "median",
            "smooth",
            "local_q",
            "local",
            "flex",
            "residual",
        )
    ],
    "paired": [
        ("lung", "blood"),
        ("lung", "fit_blood"),
        ("joint", "fit_blood"),
        ("anchored", "fit_blood"),
        ("product", "joint"),
        ("joint", "lung"),
    ],
    "cells": [("at2", "neighbor"), ("scar_at2", "scar_neighbor")],
}


def evaluate(data, kind, counts=None, end=60, penalty=0.1):
    if counts is None:
        counts = np.ones(len(data))
    use = counts > 0
    p, models = sim.forecasts(data[use], counts[use], kind, end, penalty)
    s = {k: p.score(v) for k, v in models.items()}
    gain = {
        a + " vs " + b: 100 * (1 - s[a]["error"] / s[b]["error"])
        for a, b in COMPARISONS[kind]
    }
    return {"pairs": int(p.weights.sum()), "scores": s, "gain": gain}


def bootstrap(a, kind):
    rng = np.random.default_rng(779)
    reps = []
    for _ in range(2000):
        counts = rng.multinomial(len(a), np.ones(len(a)) / len(a))
        try:
            reps.append(evaluate(a, kind, counts))
        except sim.NoComparisons:
            pass
    if len(reps) < 1800:
        raise ValueError("Too many failed bootstrap samples")
    return {
        "valid": len(reps),
        "ranges": {
            k: np.quantile([z["gain"][k] for z in reps], [0.025, 0.975]).tolist()
            for k in reps[0]["gain"]
        },
        "concordance_ranges": {
            k: np.quantile(
                [z["scores"][k]["concordance"] for z in reps], [0.025, 0.975]
            ).tolist()
            for k in reps[0]["scores"]
        },
    }


def shuffle(a, main):
    counts = np.ones(len(a))
    q = np.floor(4 * sim.burden(a[:, 2], counts))
    p = sim.Pairs(a[:, 0], a[:, 1], counts)
    rng = np.random.default_rng(1598)
    n = 0
    for _ in range(9999):
        y = p.score(p.predict(rng.permutation(q)))["error"]
        n += int(y <= main + 1e-12)
    return (n + 1) / 10000


def run(data):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    result = {"plan": PLAN}
    for kind, a in data.items():
        m = evaluate(a, kind)
        m.update(
            n=len(a),
            events=int(sum((a[:, 1] == 1) & (a[:, 0] <= 60))),
            all_events=int(a[:, 1].sum()),
        )
        m.update(bootstrap(a, kind))
        if kind != "cells":
            m["penalty"] = {
                str(lam): evaluate(a, kind, penalty=lam)["gain"] for lam in (0.01, 1.0)
            }
        result[kind] = m
    a = data["lung"]
    m = result["lung"]
    m["horizons"] = {str(end): evaluate(a, "lung", end=end) for end in (36, np.inf)}
    m["shuffle"] = shuffle(a, m["scores"]["lung"]["error"])
    gain = "lung vs flat"
    m["omissions"] = np.percentile(
        [
            evaluate(np.delete(a, j, axis=0), "lung")["gain"][gain]
            for j in range(len(a))
        ],
        [0, 100],
    ).tolist()
    m["transport"] = bool(
        m["gain"][gain] > 5
        and m["ranges"][gain][0] > 0
        and m["scores"]["lung"]["concordance"] > 0.6
        and m["shuffle"] < 0.025
        and m["omissions"][0] > 0
        and min(t["gain"][gain] for t in m["horizons"].values()) > 0
        and min(m["gain"][k + " vs flat"] for k in ("low", "high")) > 0
    )
    m["advantage"] = m["transport"] and all(
        m["ranges"][k][0] > 0 and min(z[k] for z in m["penalty"].values()) > 0
        for k in ("lung vs local_q", "lung vs local", "lung vs flex")
    )
    g = result["paired"]
    g["additional"] = {
        k: g["gain"][k] > 5 and g["ranges"][k][0] > 0
        for k in g["gain"]
        if k.endswith("vs fit_blood")
    }
    result["cells"]["specific"] = all(
        z[0] > 0 for z in result["cells"]["ranges"].values()
    )
    return result


def clean(v):
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, dict):
        return {k: clean(t) for k, t in v.items()}
    if isinstance(v, list):
        return [clean(t) for t in v]
    return round(float(v), 8) if isinstance(v, (np.floating, float)) else v


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    payload = (
        json.dumps(
            clean(run(load(args.folder, args.download))), allow_nan=False, indent=2
        )
        + "\n"
    )
    path = HERE / "results.json"
    if args.check:
        if path.read_text() != payload:
            raise ValueError("Results changed")
        print("Biopsy follow-up, refits and cell checks reproduced.")
    else:
        path.write_text(payload)
