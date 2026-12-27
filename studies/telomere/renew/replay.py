"""Check all archived results or rerun from the public sources in a private cache."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import ceiling, evaluate, offset, stress, verify, view
from .sources import HERE, read

RUNS = [
    ("PLAN", evaluate, "results"),
    ("OFFSET", offset, "offset"),
    ("STRESS", stress, "stress"),
    ("CEILING", ceiling, "ceiling"),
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
    a = archives["offset"]
    if d["cll"] or d["amount"] or d["germany"]:
        raise ValueError("Unexpected initial verdict")
    if (
        set(d["tests"]) != {"spain_uk", "uk_spain", "uk_germany", "spain_germany"}
        or d["tests"].keys() != a["tests"].keys()
    ):
        raise ValueError("Missing direction")
    for name, t in d["tests"].items():
        u = a["tests"][name]
        if not same(
            archives["ceiling"]["tests"][name]["mse"], u["curve"]["rawSignal"][10]
        ):
            raise ValueError("Hindsight check mismatch")
        for pair, info in t["change"].items():
            left, right = pair.split("_")
            if not same(
                info[0],
                evaluate.gain(t["scores"][left]["mse"], t["scores"][right]["mse"]),
            ):
                raise ValueError("Score mismatch")
        for k in ("raw", "rawSignal"):
            s = t["scores"][k]
            if not same(s["mse"], u["curve"][k][0]) or not same(
                s["ordered"], u["order"][k]
            ):
                raise ValueError("Different source or predictions")
            for j, loss in enumerate(u["curve"][k][1:], 1):
                if not same(loss, s["variance"] * t["n"] / (t["n"] - 1) * (1 + 1 / j)):
                    raise ValueError("Incorrect recalibration")
        for k, v in u["gain"].items():
            if not same(
                v[0], evaluate.gain(u["curve"]["rawSignal"][10], u["curve"][k][10])
            ):
                raise ValueError("Offset discrepancy")
        for budget in ("ten", "thirty", "resampled"):
            for row in u[budget].values():
                if not same(
                    row["change"][0],
                    evaluate.gain(u[budget]["import_rawSignal"]["mse"], row["mse"]),
                ):
                    raise ValueError("Budget comparison mismatch")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, score ratios, calibration curves and demo match the archive.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, k in RUNS:
            results = code.run(args.cache, args.download)
            if not same(results, saved[k]):
                raise ValueError(k + " mismatch")
            print("Reproduced", k, flush=True)
        verify.check(read(args.cache)[0], saved["offset"]["tests"])
        print("Independent augmented least squares matched 656 calibration values.")
    elif args.download:
        p.error("Supply a private cache location.")


if __name__ == "__main__":
    main()
