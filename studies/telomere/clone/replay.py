"""Check all archived results or rerun from the public sources in a private cache."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import audit, evaluate, signature, specificity, view
from .sources import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("SIGNATURE", signature, "signature"),
    ("AUDIT", audit, "audit"),
    ("SPECIFICITY", specificity, "specificity"),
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
    d = archives["signature"]
    if archives["results"]["passed"] or not d["passed"] or d["ahead"]:
        raise ValueError("Unexpected verdict")
    for k in ["uk", "spain", "memory"]:
        for v in d[k].values():
            for key in ["local", "fixed", "presence"]:
                if key in v:
                    expected = 100 * (1 - (v["rmse"][key] / v["rmse"]["base"]) ** 2)
                    if abs(expected - v[key][0]) > 1e-5:
                        raise ValueError("Error ratio mismatch")
        if k != "memory":
            for key in ["local", "fixed", "vs_local", "external"]:
                val = d[k]["main"][key]
                if not same(
                    archives["audit"]["refit"][k][key][0],
                    val if key == "external" else val[0],
                ):
                    raise ValueError("Weighted solver disagrees")
    for k in ["spain", "germany"]:
        r = archives["specificity"][k]
        if len(r["all"]) != 48 or r["better"][0] != 0:
            raise ValueError("Check pattern comparison")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Outdated demo")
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
