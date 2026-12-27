"""Whole-person, one-step transfer stress test."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_visits import forecast, transitions
from studies.telomere.tissues.evaluate import clean

from .sources import load

HERE = Path(__file__).parent
PLAN = "119e2be29c64d317500875c88d44f9dd1662b5798a744d1f56e86f981da9b97f"
RHO = 0.168531
ADDITIONS = [("linked", "base"), ("joint", "local"), ("joint2", "local2")]
CONTROLS = [
    "repeat",
    "history",
    "phase",
    "local",
    "local2",
    "joint",
    "joint2",
    "reference",
]


def errors(panel, controls=True):
    out = {}
    for who in np.unique(panel.person):
        predictions = forecast(panel, who, RHO, controls=controls)
        actual = panel.change[panel.person == who]
        for k, v in predictions.items():
            e = v - actual
            out.setdefault(k, []).append([np.mean(e**2), np.mean(abs(e)), np.mean(e)])
    return {k: np.array(v) for k, v in out.items()}


def gain(loss, a, b):
    return 100 * (1 - loss[a][:, 0].mean() / loss[b][:, 0].mean())


def swaps(panel):
    # A common complete window for time-aligned source assignments.
    series = [
        np.flatnonzero((panel.person == i) & (panel.step < 3))
        for i in np.unique(panel.person)
    ]
    selected = np.stack([v for v in series if np.array_equal(panel.step[v], [0, 1, 2])])
    if selected.shape != (4, 3):
        raise ValueError("Unexpected matched coverage")
    p = panel.subset(selected.ravel())
    stats = []
    for perm in permutations(selected):
        a = replace(p, other=panel.other[np.stack(perm).ravel()])
        stats.append(gain(errors(a, False), "linked", "base"))
    return {
        "people": 4,
        "transitions": 12,
        "gain": stats[0],
        "assignments": len(stats),
        "at_least_as_good": int(sum(v >= stats[0] - 1e-10 for v in stats)),
        "median_wrong": np.median(stats[1:]),
    }


def score(panel):
    people = np.unique(panel.person)
    loss = errors(panel)
    n = len(people)
    idx = np.array(list(product(range(n), repeat=n)))
    cuts = [errors(panel.subset(panel.person != i)) for i in people]
    results = {}
    for a, b in ADDITIONS + [("linked", j) for j in [*CONTROLS, "opposite"]]:
        draws = 100 * (1 - loss[a][idx, 0].mean(1) / loss[b][idx, 0].mean(1))
        omissions = [gain(err, a, b) for err in cuts]
        results[a + "_vs_" + b] = {
            "gain": gain(loss, a, b),
            "range": np.percentile(draws, [2.5, 97.5]).tolist(),
            "wins": int(sum(loss[a][:, 0] < loss[b][:, 0])),
            "refit_range": [min(omissions), max(omissions)],
        }
    return {
        "people": n,
        "transitions": len(panel.person),
        "counts": np.bincount(panel.step).tolist(),
        "resamples": len(idx),
        "scores": {
            k: {
                "rmse": np.sqrt(v[:, 0].mean()),
                "mae": v[:, 1].mean(),
                "bias": v[:, 2].mean(),
            }
            for k, v in loss.items()
        },
        "comparisons": results,
    }


def study(folder, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    signals, ref = load(folder, download)
    primary = transitions(signals, ref)
    secondary = transitions(signals, ref, 1)
    result = score(primary)
    test = swaps(primary)
    comp = result["comparisons"]
    link = (
        all(
            c["gain"] >= 5 and c["range"][0] > 0 and c["refit_range"][0] > 0
            for a, b in ADDITIONS
            for c in [comp[a + "_vs_" + b]]
        )
        and test["at_least_as_good"] / test["assignments"] < 0.05
    )
    better = link and all(comp["linked_vs_" + k]["range"][0] > 0 for k in CONTROLS)
    return {
        "plan": PLAN,
        "rho": RHO,
        "genomic": result,
        "cell_free": score(secondary),
        "swap": test,
        "connection": bool(link),
        "superiority": bool(better),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = HERE / "results.json"
    data = (
        json.dumps(
            clean(study(args.directory, args.download)), indent=2, allow_nan=False
        )
        + "\n"
    )
    if args.check:
        if out.read_text() != data:
            raise SystemExit("Mission replay differs")
        print("Mission checks match.")
    else:
        out.write_text(data)
