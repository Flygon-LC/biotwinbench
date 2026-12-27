"""Which labels account for the apparent gain? What would a perfectly specified tree show?"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict

import numpy as np

from biotwinbench.simulators.telomere_lineage import (
    centered_precision,
    ideal_errors,
    loss,
    nuisance,
    root_covariance,
    standardized,
)

from .evaluate import clean, pool, reductions
from .sources import (
    FILE,
    FILES,
    HERE,
    TREES,
    A,
    block,
    cml_trees,
    groups,
    newick,
    paths,
    verify,
)

PLAN = "abe1f1c244d753c1e0727366afd5cb48d966e9cf6e5400ac140e705e84b464e1"


def technical(g, metadata, setting):
    data = np.array(metadata)
    extra = standardized(np.column_stack([np.log(data[:, :2]), data[:, 2]]))
    x = np.column_stack([nuisance(g.x), extra / np.sqrt(5)])
    p = centered_precision(root_covariance(g, setting) + setting[1] * (x @ x.T))
    return np.mean(((p @ g.y) / p.diagonal()) ** 2)


def boundaries(retained, meta, settings):
    output = {}
    mixed = defaultdict(set)
    for d, visit, run, status in retained:
        mixed[d, visit, run].add(status)
    selected = {d for (d, _, _), tags in mixed.items() if len(tags) == 2}
    for name, ids in {
        "neither": [0, 1],
        "run": [0, 1, 2],
        "status": [0, 1, 3],
        "both": [0, 1, 2, 3],
    }.items():
        grouped = defaultdict(list)
        for key, v in retained.items():
            grouped[tuple(key[i] for i in ids)].extend(v)
        scores = defaultdict(list)
        for k, v in grouped.items():
            g = block(v)
            for m, item in settings.items():
                scores[k[0], m].append((loss(g, item), len(v)))
                if name == "both" and m in ("nuisance", "linked"):
                    scores[k[0], m + "_tech"].append(
                        (technical(g, [meta[id(row)] for row in v], item), len(v))
                    )
        donors = sorted({d for d, m in scores})
        methods = sorted({m for d, m in scores})

        def summary(people, scores=scores, methods=methods):
            values = {}
            for m in methods:
                losses = []
                for d in people:
                    a, w = zip(*scores[d, m])
                    losses.append(np.average(a, weights=w))
                values[m] = np.array(losses)

            def delta(k, j):
                a, b = values[k], values[j]
                diff = reductions(a.sum() - a, b.sum() - b)
                return {
                    "gain": reductions(a.mean(), b.mean()),
                    "omit": [min(diff), max(diff)],
                    "wins": int(np.sum(a < b)),
                }

            result = {
                "n": len(people),
                "mse": {k: v.mean() for k, v in values.items()},
                "vs_mean": delta("linked", "mean"),
                "vs_nuisance": delta("linked", "nuisance"),
                "vs_similarity": delta("linked", "similarity"),
            }
            if "linked_tech" in values:
                result["technical"] = delta("linked_tech", "nuisance_tech")
            return result

        output[name] = {
            "groups": len(grouped),
            "targets": sum(map(len, grouped.values())),
            "all": summary(donors),
            "mixed": summary(sorted(selected)),
        }
    return output


def expected(groups):
    out = []
    for i in range(19):
        d = defaultdict(list)
        for g in groups:
            d[g.donor].append(ideal_errors(g.mutation, i / 20))
        a, b = pool(d).mean(0)
        out.append(
            {
                "fraction": i / 20,
                "mean": a,
                "oracle": b,
                "gain": reductions(b, a),
                "star": 0.0,
            }
        )
    return out


def analyze(folder):
    p = verify(folder, False, FILES)
    with (p / A).open() as f:
        retained, meta = groups(
            list(csv.DictReader(f)), paths(cml_trees(p)), True, diagnostic=True
        )
    with (p / FILE).open() as f:
        stem, _ = groups(
            list(csv.DictReader(f)),
            paths(newick((p / name).read_text()) for name in TREES),
            False,
        )
    frozen = json.loads((HERE / "results.json").read_text())["cml"]["from_other_study"]
    settings = {
        m: (m, *frozen[m])
        for m in ("linked", "mean", "nuisance", "similarity", "topology")
    }
    return {
        "plan": PLAN,
        "labels": boundaries(retained, meta, settings),
        "ideal": {
            "stem": expected(stem),
            "cml": expected([block(v) for v in retained.values()]),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if hashlib.sha256((HERE / "BOUNDARY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    s = json.dumps(clean(analyze(args.folder)), indent=2, allow_nan=False) + "\n"
    if args.check:
        if (HERE / "boundary.json").read_text() != s:
            raise SystemExit("Mismatch")
        print("Lineage sensitivity checks matched.")
    else:
        print(s, end="")
