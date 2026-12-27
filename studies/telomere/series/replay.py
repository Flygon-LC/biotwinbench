"""Check all archived results or rerun from the public sources in a private cache."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import evaluate, multiple, order, placebo, predict, target, view
from .sources import HERE, NAMES

RUNS = [
    ("PLAN", evaluate, "results"),
    ("PLAN", predict, "forecasts"),
    ("MULTIPLE", multiple, "multiple"),
    ("TARGET", target, "target"),
    ("ORDER", order, "order"),
    ("PLACEBO", placebo, "placebo"),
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
    r, f, m, t, o, p = [archives[name] for _, _, name in RUNS]
    if f["linked_separate"]["meets"] or len(m["links"]) != 52 or m["selected"]:
        raise ValueError("Missing negative evidence")
    for row in f.values():
        if not isinstance(row, dict):
            continue
        for key, item in row["comparisons"].items():
            a, b = key.split("_")
            if not same(
                item["gain"][0], 100 * (1 - (row["rmse"][a] / row["rmse"][b]) ** 2)
            ):
                raise ValueError("Forecast comparison mismatch")
    for k in NAMES:
        src = r["main"] if k == "telomere" else r["indicators"][k]
        if not same(src["age"][1][0], t["metrics"][k]["observed"][0]):
            raise ValueError("Independent correlations disagree")
        if not same(
            t["metrics"][k]["gain"]["middle_base"][0],
            o["sweden"]["metrics"][k][1]["real"],
        ):
            raise ValueError("Independent regressions disagree")
    for name in ("sweden", "california"):
        d = o[name]
        if set(d["metrics"]) != set(p[name]["metrics"]):
            raise ValueError("Lost measurements")
        for i in (0, 1):
            for value in ("real", "shuffle"):

                def get(row, i=i, value=value):
                    x = row[i][value]
                    return x if value == "real" else x[0]

                if not same(
                    get(d["average"]),
                    sum(map(get, d["metrics"].values())) / len(d["metrics"]),
                ):
                    raise ValueError("Averages do not match")
        for row in p[name]["metrics"].values():
            for k in ["shared", "separate"]:
                if not same(
                    row[k]["shuffle_gain_pct"],
                    100
                    * (2 * row["weight"] * row[k]["correlation"] - row["weight"] ** 2),
                ):
                    raise ValueError("Timing check failed")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, scores, timing controls and demo match the archive.")
    if args.cache:
        if args.cache.resolve().is_relative_to(HERE.parents[2]):
            p.error("Use a private cache outside the checkout.")
        for _, code, k in RUNS:
            results = code.run(args.cache, args.download)
            if not same(results, saved[k]):
                raise ValueError(k + " mismatch")
            print("Reproduced", k, flush=True)
    elif args.download:
        p.error("Supply a private cache location.")


if __name__ == "__main__":
    main()
