"""Check all archived results or rerun from the public sources in a private cache."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import direct, evaluate, gap, limit, stress, units, view
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("LIMIT", limit, "limit"),
    ("STRESS", stress, "stress"),
    ("UNITS", units, "units"),
    ("GAP", gap, "gap"),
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
            raise ValueError("Plan mismatch")
        archives[name] = data
    r, l, t, u, g = archives.values()
    if (
        r["passes"]
        or not r["technical_flag"]
        or r["n"] != 116
        or l["primary"]["n"] != r["n"]
    ):
        raise ValueError("Check primary result")
    if not same(r["linear"]["fixed_transfer"], l["primary"]["retuned"]) or not same(
        l["primary"]["adjusted"], u["linear"]["lines"]["partial"]
    ):
        raise ValueError("Disagreement across studies")
    for mode in ["linear", "rank", "control"]:
        model = g["negative_linear" if mode == "control" else "full_" + mode]
        for src, target in [("uk", "spain"), ("spain", "uk")]:
            a = model[src]
            if not same(a["leukemia"][0], u[mode][target][src]["gain"]) or not same(
                a["lines"][0], u[mode]["lines"][src]["gain"]
            ):
                raise ValueError("Independent transfer estimates disagree")
            for dest in ("lines", "germany"):
                if not same(a["gap_" + dest][0], a["leukemia"][0] - a[dest][0]):
                    raise ValueError("Contrast arithmetic")
    for k in ("primary", "window", "assembly"):
        if not same(limit.ratio(l[k]["frozen"], 0), 1.0) or not same(
            limit.ratio(l[k]["hindsight"], l[k]["hindsight"]["high"]), 1.0
        ):
            raise ValueError("Profile root")
        for b in ("1.82", "2.177"):
            q = t[k][b]
            if min(q["lower"], *q["omit"], *q["seeds"]) <= 0:
                raise ValueError("Numerical transfer sensitivity")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Stale demo")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, scores, transfer checks and demo match the archive.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, k in RUNS:
            results = code.build(args.cache, args.download)
            if not same(results, saved[k]):
                raise ValueError(k + " mismatch")
            print("Reproduced", k, flush=True)
        delta = direct.check(gap.inputs(args.cache, False), saved["gap"])
        print(
            f"36 direct regression checks passed. Largest absolute difference {delta:.2g} points."
        )
    elif args.download:
        p.error("Supply a private cache location.")


if __name__ == "__main__":
    main()
