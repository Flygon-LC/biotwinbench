"""Verify aggregate identities offline or recalculate all panels from source tables."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import audit, evaluate, pools, sources, transfer, visibility
from .sources import HERE

PLANS = {
    "results": ("PLAN", evaluate.PLAN),
    "audit": ("STRESS", audit.NOTE),
    "visibility": ("VISIBILITY", visibility.PLAN),
    "transfer": ("TRANSFER", transfer.PLAN),
}


def match(a, b, at="root"):
    if type(a) is not type(b):
        raise ValueError(f"Changed type at {at}")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f"Changed fields at {at}")
        for k in a:
            match(a[k], b[k], f"{at}/{k}")
    elif isinstance(a, list):
        for j, (u, v) in enumerate(zip(a, b, strict=True)):
            match(u, v, f"{at}/{j}")
    elif isinstance(a, float):
        if not (math.isfinite(a) and math.isclose(a, b, abs_tol=2e-6, rel_tol=1e-9)):
            raise ValueError(f"Changed value at {at}")
    elif a != b:
        raise ValueError(f"Mismatch at {at}")


def read():
    docs = {}
    for key, (name, digest) in PLANS.items():
        d = json.loads((HERE / (key + ".json")).read_text())
        if (
            d["plan"] != digest
            or sha256((HERE / (name + ".md")).read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Changed plan")
        docs[key] = d
    return docs


def check(docs):
    r, a, v, t = [docs[k] for k in PLANS]
    main = r["tests"]["main"]
    match([main[k] for k in ("pairs", "samples", "positive_count")], [37, 25, 26])
    match([r["passed"], t["passed"]], [False, False])
    match(main["gain"]["distance"][0], a["fit"]["fixed"])
    match(main["gain"]["distance"][0], v["real_gain"][0])
    match(main["effects"]["gap"][0], v["real_gap"][0])
    for key, z in r["tests"].items():
        for name, values in z["gain"].items():
            base = name.split("_")[0] if "_" in name else "zero"
            match(values[0], 100 * (1 - (z["rmse"][name] / z["rmse"][base]) ** 2))
            if key in ("ont", "assembly") and base in ("sensor", "tech"):
                raise ValueError("Outcome in predictors")
    for panel in t["panels"].values():
        for z in panel.values():
            for k, i in [("vs_fit", 1), ("vs_zero", 0)]:
                match(z["rmse"][2], z["rmse"][i] * math.sqrt(1 - z[k][0] / 100))
    for mode in ["random", "count", "fraction", "median"]:
        start, mid, end = v[mode]["scenarios"]
        for k in ["gain", "gap", "positive"]:
            match(mid[k][0], (start[k][0] + end[k][0]) / 2)


def rebuild(folder, download, docs):
    raw, pairs = sources.load(folder, download)
    results = evaluate.run(raw, pairs)
    main = evaluate.subsets(pairs)["main"]
    for name, value in [
        ("results", results),
        ("audit", audit.run(main, results)),
        ("visibility", visibility.run(main)),
        ("transfer", transfer.run(*pools.load(folder, download))),
    ]:
        match(docs[name], json.loads(evaluate.dump(value)), name)
    print("All four source replays matched.")


def main():
    from .view import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", nargs="?", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    docs = read()
    check(docs)
    if render() != (HERE / "demo.html").read_text():
        raise ValueError("Outdated demo")
    print("Plans, score identities and demo verified. Neither forecast passed.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            parser.error("Keep inputs outside the checkout")
        rebuild(args.cache, args.download, docs)
    elif args.download:
        parser.error("Provide an external cache directory")


if __name__ == "__main__":
    main()
