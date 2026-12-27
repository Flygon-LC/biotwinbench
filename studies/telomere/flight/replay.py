"""Check archived flight results or recompute from pinned public files."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import direct, evaluate, offset, sources, view
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("OFFSET", offset, "offset"),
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
            raise ValueError("Plan digest mismatch")
        archives[name] = data
    r, o = archives["results"], archives["offset"]
    if r["passes"] or r["transfer"]["passes"] or r["primary"]["n"] != 11:
        raise ValueError("Unexpected primary pass flag")
    if not same(
        r["primary"]["errors"]["repeat_average"]["mse"],
        o["visits"]["R+180"]["errors"]["zero_offset"]["mse"],
    ):
        raise ValueError("Zero-offset baseline disagrees with repeat_average")
    for key in ("published", "swapped", "omit_final_two"):
        b = o["hindsight"][key]
        for root in b["unshifted_roots"]:
            if not same(offset.unshifted_ratio(b, root), 1.0):
                raise ValueError("Hindsight break-even root mismatch")
        if offset.unshifted_ratio(b, b["optimal_beta"]) >= 1.0:
            raise ValueError("Hindsight optimum failed")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Stale demo.html")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, aggregate archives, hindsight roots and demo match.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, key in RUNS:
            recomputed = code.build(args.cache, args.download)
            if not same(recomputed, saved[key]):
                raise ValueError(key + " reproduction mismatch")
            print("Reproduced", key, flush=True)
        count, delta = direct.check(
            sources.read(args.cache, False), saved["results"], saved["offset"]
        )
        print(
            f"{count} direct augmented least-squares checks passed. Largest difference {delta:.2g}."
        )
    elif args.download:
        p.error("Supply a private cache folder outside the project.")


if __name__ == "__main__":
    main()
