"""Does the second signal help beyond a moving average?"""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_visits import innovations, update

from .evaluate import HERE, RHO, clean, load

PLAN = "6bc030d374349a0019d6f259fc2347bb5a09262e3acff6a1a039ace5bc94c91b"


def errors(panel):
    loss = {}
    for i in np.unique(panel.person):
        y = panel.change[panel.person == i]
        for name, prediction in update(panel, i, RHO).items():
            loss.setdefault(name, []).append(np.mean((prediction - y) ** 2))
    return {k: np.asarray(v) for k, v in loss.items()}


def assess(p):
    people = np.unique(p.person)
    n = len(people)
    loss = errors(p)
    idx = np.asarray(list(product(range(n), repeat=n)))
    cuts = [errors(p.subset(p.person != i)) for i in people]

    def stats(a, b):
        def gain(row):
            return 100 * (1 - row[a].mean() / row[b].mean())

        boot = 100 * (1 - loss[a][idx].mean(1) / loss[b][idx].mean(1))
        refit = [gain(c) for c in cuts]
        return {
            "gain": gain(loss),
            "range": np.percentile(boot, [2.5, 97.5]).tolist(),
            "refit_range": [min(refit), max(refit)],
        }

    pairs = [
        ("plus", "mean"),
        ("technical", "mean"),
        ("plus", "technical"),
        ("own_plus", "own"),
        ("both", "own"),
        ("own_plus", "both"),
        ("nuisance_plus", "nuisance"),
        ("all", "nuisance"),
        ("nuisance_plus", "all"),
    ]
    delta = {a + "_vs_" + b: stats(a, b) for a, b in pairs}
    stable = delta["plus_vs_mean"]["refit_range"][0] > 0 and all(
        delta[k]["range"][0] > 0
        for k in [
            "plus_vs_mean",
            "own_plus_vs_own",
            "both_vs_own",
            "nuisance_plus_vs_nuisance",
            "all_vs_nuisance",
        ]
    )
    return {
        "people": n,
        "n": len(p.person),
        "rmse": {k: np.sqrt(v.mean()) for k, v in loss.items()},
        "comparisons": delta,
        "stable": bool(stable),
    }


def study(folder):
    if sha256((HERE / "HISTORY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    results = {"plan": PLAN}
    x, r = load(folder)
    for j, k in enumerate(["genomic", "cell_free"]):
        p = innovations(x, r, j)
        results[k] = {"all": assess(p), "later": assess(p.subset(p.step > 0))}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = HERE / "history.json"
    text = json.dumps(clean(study(args.directory)), indent=2, allow_nan=False) + "\n"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("History replay differs")
        print("History checks match.")
    else:
        path.write_text(text)
