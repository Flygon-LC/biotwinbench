"""Aggregate-only RNA checks, including cases that fail to transfer."""

import numpy as np

from biotwinbench.simulators.telomere_transcript import (
    association,
    compare,
    source_bounds,
)

from .sources import check, dna, points, tables, verify


def compute(folder, download=False):
    path = verify(folder, download)
    x, y, g = points(path)
    direct = association(x, y, g, np.random.default_rng(40))
    rounded = association(np.round(x, 1), np.round(y, 1), g, np.random.default_rng(40))
    data, prom = tables(path)
    keys = data["Blood"]["keys"]
    check(data["Fibroblast"]["keys"] == keys)
    chrom, static, external, idx = dna(path, keys, prom)
    results = {
        "direct": direct,
        "rounded": rounded,
        "ends": len(chrom),
        "chromosomes": len(np.unique(chrom)),
    }
    for scheme in ["column", "global", "two_shades", "common_age"]:
        out = {}
        summary = []
        for name, t in data.items():
            age = t["age"]
            cut = t["cut"] if scheme != "common_age" else 60
            who = [age < 30, (age >= 30) & (age < cut), age >= cut]
            levels = t["levels"]
            threshold = {
                "column": levels.min(0),
                "global": 0,
                "two_shades": 1,
                "common_age": levels.min(0),
            }[scheme]
            visible = levels > threshold
            p = np.array([visible[:, m].mean(1) for m in who])
            out[name] = {
                "n": [int(v.sum()) for v in who],
                "rates": {
                    k: p[:, a:b].mean(1).tolist()
                    for k, a, b in [("I", 0, 38), ("II", 38, 42), ("III", 42, 61)]
                },
            }
            if name == "Blood":
                m = age >= 30
                out[name]["bounds"] = source_bounds(
                    age[m], visible[:38, m].mean(0), t["source"][m], cut
                )
            summary.append((p[1, idx], p[2, idx] - p[1, idx]))
        for i, key in enumerate(["to_fibroblast", "to_blood"]):
            out[key] = compare(
                chrom,
                static,
                external,
                summary[i],
                summary[1 - i],
                404 + i,
                499 if scheme == "column" else 0,
            )
        results[scheme] = out
    return results


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(compute(sys.argv[1]), indent=2))
