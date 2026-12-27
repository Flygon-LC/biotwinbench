"""Check all archived results or rerun from the public sources in a private cache."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import bounds, evaluate, margin, view
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("BOUNDS", bounds, "bounds"),
    ("MARGIN", margin, "margin"),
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
    for key in ("uk_present", "uk_dose", "spain_present", "spain_dose"):
        for row, cap in [("tight", "0.5"), ("main", "1"), ("loose", "2")]:
            a = archives["results"]["cohorts"][key][row]
            b = archives["bounds"][key][cap]
            if (
                a["pairs"] != b["n"]
                or not b["fewest"][0] <= a["wins"] + 0.5 * a["ties"] <= b["most"][0]
            ):
                raise ValueError("Not a possible pairing")
        z = archives["results"]["cohorts"][key]
        if "refit" in z:
            ref = z["refit"]
            if not same(100 * (1 - ref["mse"][1] / ref["mse"][0]), ref["gain"][0]):
                raise ValueError("Refit mismatch")
    for name in ("uk", "spain"):
        table = archives["margin"][name]
        if any(not same(q["cost"], q["relaxed"]) for q in table) or not same(
            table[-1]["cost"], archives["bounds"][name + "_present"]["1"]["cost"]
        ):
            raise ValueError("Missing certificate")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, scores, pairing bounds and demo match the archive.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, k in RUNS:
            results = code.build(args.cache, args.download)
            if not same(results, saved[k]):
                raise ValueError(k + " mismatch")
            print("Reproduced", k, flush=True)
    elif args.download:
        p.error("Supply a private cache location.")


if __name__ == "__main__":
    main()
