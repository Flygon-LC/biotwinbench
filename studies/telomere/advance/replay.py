"""Check all archived results or rerun from the public sources in a private cache."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import audit, evaluate, limit, transition, view
from .sources import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("TRANSITION", transition, "transition"),
    ("AUDIT", audit, "audit"),
    ("LIMIT", limit, "limit"),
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
    d = archives["results"]
    a = archives["audit"]
    t = archives["transition"]
    l = archives["limit"]
    if d["passed"] or d["second"]["samples"] != 64:
        raise ValueError("Unexpected primary verdict")
    if (
        sha256((HERE / "SUPPLEMENT.md").read_bytes()).hexdigest() != audit.SUPPLEMENT
        or a["supplement"] != audit.SUPPLEMENT
    ):
        raise ValueError("Mismatch")
    for case in ("second", "pairs", "last"):
        v = d[case]
        u = t[case]
        if not same(u["scores"]["state"], v["scores"]["state"]):
            raise ValueError("State model mismatch")
        for k in ("state", "interactions", "base"):
            x = v["scores"]["expanded" if k == "interactions" else "full"]
            if not math.isclose(
                v["gains"][k][0], 100 * (1 - x / v["scores"][k]), abs_tol=2e-7
            ):
                raise ValueError("Gain mismatch")
        h = l[case]
        intercept, b, c = h["curve"]
        if not same(h["half"], intercept + b / 2 + c / 4) or not same(
            h["floor"] - h["half"], h["margin"]
        ):
            raise ValueError("Curve mismatch")
        for f in h["interval"]:
            if not same(h["floor"], intercept + b * f + c * f * f):
                raise ValueError("Incorrect comparison interval")
    if not same(a["bounds"]["markers_hist"]["brier"], l["second"]["floor"]):
        raise ValueError("Lookup mismatch")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, score ratios, independent refits and demo match the archive.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, k in RUNS:
            results = json.loads(evaluate.dump(code.run(args.cache, args.download)))
            if not same(results, saved[k]):
                raise ValueError(k + " mismatch")
            print("Reproduced", k, flush=True)
    elif args.download:
        p.error("Supply a private cache location.")


if __name__ == "__main__":
    main()
