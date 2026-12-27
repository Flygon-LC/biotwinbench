"""Verify archived three-country Hayflick results or recompute from pinned sources."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import cancellation, direct, evaluate, sources, view
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("CANCELLATION", cancellation, "cancellation"),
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
    r, c = archives["results"], archives["cancellation"]
    if (
        r["passes"]
        or r["usa_sturm"]["passes"]
        or evaluate.usa_passes(r["usa_sturm"]) != r["usa_sturm"]["passes"]
        or r["korea_prospective"]["passes"]
        or not r["two_country_known_divisions"]["passes"]
    ):
        raise ValueError("Unexpected gate pass flags")
    if (
        c["korea_audit"]["division_kinematics"]["donors_improved_hayflick_vs_linear"]
        != 14
    ):
        raise ValueError("Unexpected Korean division win count")
    terms = c["korea_audit"]["three_term_log_tl_decomposition"]
    for key in ("hayflick_gated", "sturm_linear_division"):
        if not same(
            r["korea_prospective"]["scores"][key]["donor_mse"],
            terms[key]["total_mse"],
        ):
            raise ValueError(f"Cross-archive MSE mismatch for {key}")
        if not same(
            r["two_country_known_divisions"]["korea"]["scores"]["known_division_gated"][
                "donor_mse"
            ],
            terms[key]["known_division_rate_term"],
        ):
            raise ValueError(f"Known-division rate term mismatch for {key}")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Stale demo.html")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, three-country archives, decomposition checks and demo match.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, key in RUNS:
            recomputed = code.build(args.cache, args.download)
            if not same(recomputed, saved[key]):
                raise ValueError(key + " reproduction mismatch")
            print("Reproduced", key, flush=True)
        count, delta = direct.check(
            sources.read(args.cache, False), saved["results"], saved["cancellation"]
        )
        print(
            f"{count} direct augmented least-squares checks passed. Largest difference {delta:.2g}."
        )
    elif args.download:
        p.error("Supply a private cache folder outside the checkout.")


if __name__ == "__main__":
    main()
