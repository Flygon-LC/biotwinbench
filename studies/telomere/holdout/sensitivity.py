"""Post hoc stress tests of the exact-value shortcut under repeated splits."""

import numpy as np

from biotwinbench.simulators.telomere_holdout import metrics, spot_weights

from .source import load


def repeat(spots, y):
    rng = np.random.default_rng(394)
    ix = np.unique(spots, return_inverse=True)[1].reshape(spots.shape)
    floors = []
    hits = []
    for _ in range(100):
        mask = np.argsort(rng.random(spots.shape), axis=-1) < 920
        present = np.bincount(ix[~mask], minlength=ix.max() + 1) > 0
        rate = present[ix[mask]].reshape(len(y), -1).mean(1)
        floors.append(1 - (1 - rate.min()) ** 2)
        hits.append(rate.mean())
    # Unit rounding and leaving one subject out separately test overlap and dependence.
    precision = {}
    for digits in range(5):
        x = spots.round(digits)
        w, hit = spot_weights(x, mask)
        precision[str(digits)] = {
            "hit": hit,
            "seen": metrics(y, w @ y)["r2"],
            "new": metrics(y, spot_weights(x, mask, True)[0] @ y)["r2"],
        }
    return {
        "repeats": len(hits),
        "min_floor": min(floors),
        "min_hit": min(hits),
        "max_hit": max(hits),
        "last_split": precision,
    }


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(repeat(*load(sys.argv[1])[:2]), indent=2))
