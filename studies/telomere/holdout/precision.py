"""Post hoc precision stress test on the identical seeded tree split."""

import numpy as np

from biotwinbench.simulators.telomere_holdout import boosted, metrics

from .source import load


def stress(spots, y):
    rng = np.random.default_rng(3901)
    test = np.argsort(rng.random(spots.shape), axis=-1) < 920
    reduced = spots.round(0)
    scores = []
    for _ in range(24):
        r = rng.permutation(y)
        scores.append(metrics(r, boosted(reduced, test, r))["r2"])
    return {
        "seen": metrics(y, boosted(reduced, test, y)),
        "omitted": metrics(y, boosted(reduced, test, y, True)),
        "random_median": np.median(scores),
        "random_range": [min(scores), max(scores)],
    }


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(stress(*load(sys.argv[1])[:2]), indent=2))
