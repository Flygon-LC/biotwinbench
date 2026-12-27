"""Verify archived three-lab gate results or recompute from pinned sources."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import deceleration, direct, evaluate, sources, view
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("DECELERATION", deceleration, "deceleration"),
]


def same(x, y):
    if isinstance(x, dict):
        return (
            isinstance(y, dict)
            and x.keys() == y.keys()
            and all(same(x[k], y[k]) for k in x)
        )
    if isinstance(x, list):
        return (
            isinstance(y, list)
            and len(x) == len(y)
            and all(same(a, b) for a, b in zip(x, y, strict=True))
        )
    if isinstance(x, float):
        return isinstance(y, float) and math.isclose(x, y, abs_tol=1e-7, rel_tol=1e-8)
    return type(x) is type(y) and x == y


def check():
    archives = {}
    for doc, code, name in RUNS:
        data = json.loads((HERE / (name + ".json")).read_text())
        if (
            sha256((HERE / (doc + ".md")).read_bytes()).hexdigest() != code.PLAN
            or data["plan"] != code.PLAN
        ):
            raise ValueError(f"Plan digest mismatch for {doc}")
        archives[name] = data
    r, d = archives["results"], archives["deceleration"]
    if (
        r["passes"]
        or r["sturm"]["passes"]
        or r["gse268145"]["passes"]
        or r["gse227160"]["passes"]
    ):
        raise ValueError("Unexpected primary pass flag")
    if r["gse268145"]["gate_assignments"]["true_rank"] != 6:
        raise ValueError("Unexpected GSE268145 gate rank")
    for assay in ("log_ts", "pcdnamtl", "dnamtl"):
        if not same(
            r["sturm"][assay]["scores"]["gated_division"]["traj_mse"],
            d["assays"][assay]["scores"]["linear_gated"]["traj_mse"],
        ):
            raise ValueError(f"Linear gated MSE disagrees across archives for {assay}")
        if not same(
            r["sturm"][assay]["scores"]["known_division_diagnostic"]["traj_mse"],
            d["assays"][assay]["scores"]["known_division_gated"]["traj_mse"],
        ):
            raise ValueError(
                f"Known-division MSE disagrees across archives for {assay}"
            )
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Stale demo.html")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, three-lab archives, cross-checks and demo match.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, key in RUNS:
            recomputed = code.build(args.cache, args.download)
            if not same(recomputed, saved[key]):
                raise ValueError(key + " reproduction mismatch")
            print("Reproduced", key, flush=True)
        count, delta = direct.check(
            sources.read(args.cache, False), saved["results"], saved["deceleration"]
        )
        print(
            f"{count} direct augmented least-squares checks passed. Largest difference {delta:.2g}."
        )
    elif args.download:
        p.error("Supply a private cache folder outside the checkout.")


if __name__ == "__main__":
    main()
