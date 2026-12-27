"""Replay both directions of the UKB/DiscovEHR carrier comparison."""

import json

import numpy as np

from biotwinbench.simulators.telomere_carriers import (
    design,
    deviance,
    nested,
    odds,
    scramble,
)

from .sources import DENOM, ROOT

LINKS = [
    ("source", "mix"),
    ("source", "control"),
    ("source", "direct"),
    ("full", "source"),
    ("flex_full", "flex_source"),
    ("full", "mix"),
    ("full", "population"),
    ("full", "direct"),
    ("full", "control"),
    ("full", "constant"),
    ("full", "pgs"),
    ("full", "residual"),
]
SEED = 261222


def inputs(panel, dest):
    src = "UK" if dest == "US" else "US"

    def col(key):
        return np.array([r[key] for r in panel])

    offset = odds(col(dest)[:, 0], DENOM[dest][0])
    x = design(
        offset,
        odds(col(src)[:, 0], DENOM[src][0]),
        col(src)[:, 1],
        DENOM[src][1],
        col("id"),
        col("pgs"),
        col("residual"),
    )
    return x, offset, col(dest)[:, 1], DENOM[dest][1], col("family")


def num(x):
    return round(float(x), 6)


def run(panel, dest, tests=True):
    x, o, y, n, f = inputs(panel, dest)
    p, tune = nested(x, o, y, n, f)
    err = {k: deviance(y, n, v) for k, v in p.items()}
    scores = {
        k: {"deviance": num(e.sum()), "mae": num(100 * np.mean(np.abs(y / n - p[k])))}
        for k, e in err.items()
    }
    out = {"endpoints": len(panel), "families": len(set(f)), "scores": scores}
    if not tests:
        return out
    rng = np.random.default_rng(SEED)
    names = np.unique(f)
    indices = rng.integers(len(names), size=(10000, len(names)))
    pairs = {}
    for a, b in LINKS:
        u, v = [np.array([err[k][f == g].sum() for g in names]) for k in [a, b]]
        boot = 100 * (1 - u[indices].sum(axis=1) / v[indices].sum(axis=1))
        dropped = 100 * (1 - (u.sum() - u) / (v.sum() - v))
        entry = {
            "gain": num(100 * (1 - u.sum() / v.sum())),
            "interval": list(map(num, np.quantile(boot, [0.025, 0.975]))),
            "worst_drop": num(dropped.min()),
            "best_drop": num(dropped.max()),
            "families_better": int(np.sum(u < v)),
        }
        if (a, b) in [("source", "mix"), ("full", "source")]:
            shuffled = scramble(x, o, y, n, f, tune, a, rng, 999)
            entry["shuffle_p"] = num((1 + (shuffled <= u.sum() + 1e-9).sum()) / 1000)
        entry["pass"] = bool(
            entry["gain"] >= 5
            and entry["interval"][0] > 0
            and entry["worst_drop"] > 0
            and entry.get("shuffle_p", 0) < 0.05
        )
        pairs[a + "_vs_" + b] = entry
    out.update(
        comparisons=pairs,
        penalties=tune,
        contributions={
            str(g): {k: num(v[f == g].sum()) for k, v in err.items()} for g in names
        },
        predictions={
            r["label"]: {k: num(v[i] * n) for k, v in p.items()}
            for i, r in enumerate(panel)
        },
    )
    return out


def study(panel):
    results = {}
    for dest in DENOM:
        row = run(panel, dest)
        row["without_lung"] = run(
            [r for r in panel if r["family"] != "lung"], dest, False
        )
        row["without_core"] = run(
            [r for r in panel if r["id"] not in (2, 3, 5)], dest, False
        )
        results[dest] = row

    def passed(names):
        return all(r["comparisons"][k]["pass"] for r in results.values() for k in names)

    return {
        "destinations": results,
        "population_pass": passed(
            [
                "full_vs_source",
                "flex_full_vs_flex_source",
                "full_vs_mix",
                "full_vs_population",
                "full_vs_direct",
                "full_vs_control",
            ]
        ),
        "rare_pass": passed(["source_vs_mix"]),
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .sources import read

    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    result = study(read(p.parse_args().folder))
    (ROOT / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
