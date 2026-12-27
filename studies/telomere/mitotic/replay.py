"""Verify archive identities offline or recompute from pinned public tables."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import (
    bound,
    clocks,
    direct,
    evaluate,
    figure,
    limit,
    match,
    passage,
    relay,
    shape,
    sources,
    view,
)
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("MATCH", match, "match"),
    ("BOUND", bound, "bound"),
    ("SHAPE", shape, "shape"),
    ("RELAY", relay, "relay"),
    ("LIMIT", limit, "limit"),
    ("PASSAGE", passage, "passage"),
    ("CLOCKS", clocks, "clocks"),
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

    r, h, c = archives["results"], archives["relay"], archives["clocks"]
    for name in ("divisions", "methylation"):
        task = r[name]
        if task["passes"] or not same(
            task["scores"]["local"]["mse"], archives["bound"][name]["local"]
        ):
            raise ValueError("Unexpected result for " + name)
        if any(task["checks"][k]["passes"] is not True for k in ("ridge", "quadratic")):
            raise ValueError("Source comparisons changed")
    if (
        r["passes"]
        or h["workbook"]["forward"]["stable_direct"]
        or archives["passage"]["figure"] != figure.PDF
    ):
        raise ValueError("Check verdicts and figure")
    if not same(
        h["workbook"]["forward"]["scores"]["linked"]["mse"],
        archives["shape"]["methylation"]["local_growth"]["mse"],
    ):
        raise ValueError("Growth coefficient mismatch")
    for group, d in [
        (k, h["workbook"][k]) for k in ("forward", "reverse", "sturm_ts")
    ] + [("korea_ts", h["korea_ts"])]:
        for control, v in archives["limit"][group]["controls"].items():
            if not same(d["scores"][control]["mse"], v):
                raise ValueError("Refit scores differ")
    for first in ("", "_first"):
        link = c["observed" + first]
        for src, dst in (("lee", "oja"), ("oja", "lee")):
            q = archives["passage"]["to_" + dst]["log" + first]
            t = link["transfer"][src + "_to_" + dst]
            if q["wins"] != t["growth"]["won"] or not same(
                q["count_gain"], t["growth"]["gain"]
            ):
                raise ValueError("Transfer mismatch")
            for k, j in (("passage", "passage"), ("count", "growth")):
                if not same(
                    q["mse"][k + "_local"], link["local"][dst]["scores"][j]["mse"]
                ):
                    raise ValueError("Local comparison mismatch")
                lo, hi = q["models"][k]["pixel_mse"]
                if not lo <= q["mse"][k] <= hi:
                    raise ValueError("Digitization limits")
    for key, item in c.items():
        if key == "plan":
            continue
        for name in ("growth", "both"):
            if item["consistent"][name] or all(
                t[name]["passes"] for t in item["local"].values()
            ):
                raise ValueError("Unexpected replication flag")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Stale demo.html")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Eight plans, aggregate comparisons and demo match.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        root = sources.cache(args.cache, args.download)
        figure.source(root, args.download)
        for _, code, key in RUNS:
            recomputed = code.build(root)
            if not same(recomputed, saved[key]):
                raise ValueError(key + " reproduction mismatch")
            print("Reproduced", key, flush=True)
        count, delta = direct.validate(root)
        print(
            f"{count} direct augmented least-squares checks passed. Largest difference {delta:.2g}."
        )
    elif args.download:
        p.error("Supply a private cache folder outside the checkout.")


if __name__ == "__main__":
    main()
