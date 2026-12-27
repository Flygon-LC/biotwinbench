"""Paired transport tests and diagnostic comparisons."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_divisions as m

from .sources import STUDIES, load

COMPARE = [
    ("link", "add"),
    ("link", "background"),
    ("link", "base"),
    ("cluster_link", "cluster"),
    ("add", "background"),
    ("both", "past"),
    ("both", "cycling"),
    ("both", "class"),
    ("history_link", "both"),
    ("tert_history", "add"),
    ("past", "class"),
    ("cycling", "class"),
]


def boot(args):
    groups, seed, draws = args
    rng = np.random.default_rng(seed)
    xs = [m.design(groups, k) for k in m.MODELS]
    out = []
    skipped = 0
    for _ in range(draws):
        try:
            weights = [
                g.weights(
                    np.bincount(
                        rng.integers(len(g.time), size=len(g.time)),
                        minlength=len(g.time),
                    )
                )
                for g in groups
            ]
        except ValueError:
            skipped += 1
            continue
        out.append([m.predict(groups, x, weights) for x in xs])
    return out, skipped


def rounded(data):
    return np.asarray(data).round(7).tolist()


def evaluate(groups, workers=4):
    weights = [g.weights() for g in groups]

    def scores(p):
        return {k: m.predict(groups, m.design(groups, k), weights, p) for k in m.MODELS}

    point = scores(0.3)
    tasks = [(groups, 270000 + i, 25) for i in range(20)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(boot, tasks))
    arr = np.array([draw for a, _ in runs for draw in a])
    draws = dict(zip(m.MODELS, arr.swapaxes(0, 1), strict=True))
    deltas = {}
    for a, b in COMPARE:
        ci = np.percentile(m.gain(draws[a], draws[b]), [2.5, 97.5], axis=0)
        deltas[a + " vs " + b] = rounded(np.vstack([m.gain(point[a], point[b]), ci]).T)

    def compare_link(link=None, rng=None):
        return m.gain(
            m.predict(groups, m.design(groups, "link", link, rng), weights),
            point["add"],
        )

    rivals = {
        "*".join(pair): rounded(compare_link(pair))
        for pair in combinations(m.ALL[len(m.CLASS) :], 2)
    }
    rng = np.random.default_rng(275555)
    shuffled = np.array([compare_link(rng=rng) for _ in range(200)])
    sensitivity = {}
    for p in [0.1, 1.0]:
        other = scores(p)
        sensitivity[str(p)] = {
            a + " vs " + b: rounded(m.gain(other[a], other[b])) for a, b in COMPARE
        }
    return {
        "studies": {
            k: {
                "people": len(g.time),
                "events": int(g.status.sum()),
                "comparable": len(g.i),
            }
            for k, g in zip(STUDIES, groups, strict=True)
        },
        "scores": {k: rounded(v) for k, v in point.items()},
        "changes": deltas,
        "draws": len(arr),
        "empty": sum(n for _, n in runs),
        "sensitivity": sensitivity,
        "products": rivals,
        "shuffle_at_least_as_good": (shuffled >= compare_link()).sum(axis=0).tolist(),
        "shuffle_range": rounded(np.percentile(shuffled, [2.5, 97.5], axis=0).T),
    }


def run(root, download=False, workers=4):
    return {k: evaluate(g, workers) for k, g in load(root, download).items()}


if __name__ == "__main__":
    import sys

    Path(__file__).with_name("results.json").write_text(
        json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False) + "\n"
    )
