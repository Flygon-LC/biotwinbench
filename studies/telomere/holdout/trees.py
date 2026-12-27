"""Fresh exact-tree rerun. Archive scoring is independent of this backend."""

import json
import sys

import numpy as np

from biotwinbench.simulators.telomere_holdout import boosted, metrics

from .source import load


def rerun(spots, y):
    rng = np.random.default_rng(3901)
    test = np.argsort(rng.random(spots.shape), axis=-1) < 920
    seen = metrics(y, boosted(spots, test, y))
    new = metrics(y, boosted(spots, test, y, True))
    scores = []
    for _ in range(24):
        r = rng.permutation(y)
        scores.append(metrics(r, boosted(spots, test, r))["r2"])
    return {
        "seen": seen,
        "omitted": new,
        "randomized": {
            "count": len(scores),
            "median": np.median(scores),
            "minimum": min(scores),
            "maximum": max(scores),
            "at_least_seen": sum(bool(s >= seen["r2"]) for s in scores),
        },
    }


if __name__ == "__main__":
    print(json.dumps(rerun(*load(sys.argv[1])[:2]), indent=2))
