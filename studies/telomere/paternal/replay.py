"""Check summary algebra offline or reconstruct the reports with public files."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import audit, evaluate, external, pairing, view
from .sources import HERE


def validate(value, expected):
    if isinstance(expected, dict):
        if set(value) != set(expected):
            raise ValueError("Changed keys")
        for k in expected:
            validate(value[k], expected[k])
    elif isinstance(expected, list):
        for x, y in zip(value, expected, strict=True):
            validate(x, y)
    elif isinstance(expected, float):
        if not math.isclose(value, expected, abs_tol=2e-6, rel_tol=0):
            raise ValueError("Changed value")
    elif value != expected:
        raise ValueError("Changed result")


def verify():
    a, b, c, d = [
        json.loads((HERE / (k + ".json")).read_text())
        for k in ("results", "bounds", "outside", "audit")
    ]
    for file, digest in [
        ("PLAN", a["plan"]),
        ("PAIRING", b["note"]),
        ("EXTERNAL", c["plan"]),
    ]:
        if sha256((HERE / (file + ".md")).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed plan")
    for fit in [a["main"], a["trimmed"]]:
        q = fit["curve"]
        for name, k in {
            "sperm": 28.5,
            "swap": -28.5,
            "midpoint": 0,
            "newborn": 16,
            "blood": -9.5,
        }.items():
            validate(
                fit["rmse"][name], math.sqrt(q["a"] - 2 * q["b"] * k + q["c"] * k * k)
            )
    for v in b["arms"].values():
        validate(v["overlap"], 75 - sum(75 - n for n in v["counts"]))
    for name in ("unique", "hic", "all"):
        m = c[name]["metrics"]
        for model in ("fixed", "direct", "calibrated"):
            for control in ("zero", "mean", "ends"):
                validate(
                    m[model + "_vs_" + control][0],
                    100 * (1 - (m["rmse_" + model][0] / m["rmse_" + control][0]) ** 2),
                )
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Changed demo")
    print(
        "Summary checks passed. Age rule vs midpoint (% MSE gain)",
        round(a["main"]["gains"]["midpoint"], 3),
    )
    print(
        "Outside fixed gap vs zero (% MSE gain)",
        round(c["unique"]["metrics"]["fixed_vs_zero"][0], 3),
    )
    return [a, b, c, d]


def build(folder, download):
    a = evaluate.build(folder, download)
    b = pairing.run(folder, a)
    c = external.run(folder, download)
    return [evaluate.rounded(i) for i in [a, b, c, audit.run(folder, a, b, c)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download and not args.cache:
        parser.error("Specify a private cache outside the repository")
    expected = verify()
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            parser.error("Use a directory outside the checkout")
        validate(build(args.cache, args.download), expected)
        print(
            "All four reports reproduced, including literal refits and subset checks."
        )


if __name__ == "__main__":
    main()
