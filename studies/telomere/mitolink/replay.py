"""Check archive consistency or reproduce from five pinned public files."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import (
    batch,
    calendar,
    direct,
    evaluate,
    external,
    fresh,
    growth,
    mixture,
    oja,
    rate,
    shift,
    sources,
    view,
)
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("GROWTH", growth, "growth"),
    ("RATE", rate, "rate"),
    ("SHIFT", shift, "shift"),
    ("BATCH", batch, "batch"),
    ("CALENDAR", calendar, "calendar"),
    ("MIXTURE", mixture, "mixture"),
    ("FRESH", fresh, "coefficients"),
    ("EXTERNAL", external, "external"),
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
        return isinstance(y, float) and math.isclose(x, y, abs_tol=1e-11, rel_tol=1e-8)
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
    for key in ("results", "rate", "shift", "batch"):
        if archives[key]["passes"]:
            raise ValueError("Unexpected change to negative result")
    for name, src in [("sturm", "salpea"), ("salpea", "sturm")]:
        r = archives["rate"]["forecast"][name]
        v = archives["shift"]["early"][name]
        y = v["batch"]
        u = archives["batch"][name]["transfer"][src]["scores"]
        if not same(y["scores"]["scaled_ridge"], u["scaled"]) or not same(
            y["scores"]["no_growth"], u["history"]
        ):
            raise ValueError("Scaled scores disagree")
        if not same(r["local"]["scores"]["mix"], y["local"]["batch"]):
            raise ValueError("Local scores disagree")
        if not same(
            y["scores"]["scaled_ridge"], archives["calendar"][name]["scores"]["scaled"]
        ):
            raise ValueError("Calendar comparison changed original forecasts")
        b = v["bound"]
        if not b["full"]["increasing"] or any(
            b[q]["increasing"] != b[q]["trials"] for q in ("omit_source", "omit_test")
        ):
            raise ValueError("Interval bound did not pass")
        for mode in ("transfer", "local"):
            row = r[mode]
            for i, k in [(0, "days"), (10, "mix"), (20, "growth")]:
                if not same(row["profile"][i], row["scores"][k]["mse"]):
                    raise ValueError("Exponent mismatch")
    q = archives["mixture"]["all"]
    for t, k in [(0, "salpea"), (0.5, "ensemble"), (1, "sturm")]:
        row = archives["batch"]["oja"]["transfer"][k]["scores"]
        a, b, c = q["difference"]
        if not same(row["scaled"]["mse"] - row["history"]["mse"], (a * t + b) * t + c):
            raise ValueError("Mixture mismatch")
    post = archives["external"]
    if (
        post["coefficients"]
        != sha256((HERE / "coefficients.json").read_bytes()).hexdigest()
        or post["result"]["passes"]
    ):
        raise ValueError("External check changed")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Stale demo")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Nine plans, archived cross-checks and demo agree.")
    if args.cache is None:
        if args.download:
            p.error("Provide a private cache path outside the checkout.")
        return
    root = sources.cache(args.cache, args.download)
    oja.figure.source(root, args.download)
    for _, code, key in RUNS:
        if not same(saved[key], code.build(root)):
            raise ValueError("Mismatch for " + key)
        print("Reproduced", key, flush=True)
    direct.check(root, saved["results"])
    print("Independent linear forecasts and weighted scores also match.")


if __name__ == "__main__":
    main()
