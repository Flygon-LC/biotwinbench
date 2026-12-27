"""Check public summary arithmetic offline, optionally reproduce from three source files."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import audit, ceiling, evaluate, sources, view


def verify():
    sources.check()
    path = sources.HERE
    r, c, a = [
        json.loads((path / (name + ".json")).read_text())
        for name in ("results", "ceiling", "audit")
    ]

    def require(ok):
        if not ok:
            raise ValueError("Archived statistics mismatch")

    p = r["main"]
    require(r["plan"] == sources.PLAN)
    for obj, name, lock in [(c, "CEILING", ceiling.LOCK), (a, "INFLUENCE", audit.LOCK)]:
        require(
            obj["plan"]
            == lock
            == sha256((path / (name + ".md")).read_bytes()).hexdigest()
        )
    n = sum(f["n"] for f in p["folds"])
    require(n == r["participants"]["complete"] == p["count"])
    error = {k: sum(f["sse"][k] for f in p["folds"]) / n for k in p["rmse"]}
    for k, v in error.items():
        require(abs(np.sqrt(v) - p["rmse"][k]) < 1e-8)
        if k != "joint":
            require(abs(100 * (1 - error["joint"] / v) - p["versus"][k][0]) < 1e-6)
    for key in ("add", "interaction"):
        require(a[key]["orders"] == c[key]["orders"])
        require(abs(a[key]["gains"]["1"] - c[key]["best"]) < 1e-8)
        require(max(c[key]["grid"]) <= c[key]["best"] + 1e-8)
    require(evaluate.passed(r) == r["passed"])
    require(view.render() == (path / "demo.html").read_text())
    print(
        "Summary replay. Change in log T/S, gain in squared error",
        round(100 * (1 - error["joint"] / error["base"]), 4),
        "%",
    )
    print("Checked order counts, ceilings, forecast threshold and demo.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download and not args.cache:
        parser.error("Provide an external private cache path")
    verify()
    if args.cache:
        p, meta = sources.load(args.cache, args.download)
        evaluate.save(evaluate.run(p, meta), sources.HERE / "results.json", False)
        evaluate.save(ceiling.run(p), sources.HERE / "ceiling.json", False)
        evaluate.save(audit.run(p), sources.HERE / "audit.json", False)


if __name__ == "__main__":
    main()
