"""Check all archived results or rerun from the public sources in a private cache."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

from . import align, cross, evaluate, pool, repeat, scale, view, weight
from .evaluate import HERE

RUNS = [
    ("PLAN", evaluate, "results"),
    ("SCALE", scale, "scale"),
    ("ALIGN", align, "align"),
    ("WEIGHT", weight, "weight"),
    ("REPEAT", repeat, "repeat"),
    ("POOL", pool, "pool"),
    ("CROSS", cross, "cross"),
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
    r, s, a, w, t, ensemble, paired = archives.values()
    if any(r["passes"].values()) or s["change"]["passes"] or s["magnitude"]["passes"]:
        raise ValueError("Unexpected positive result")
    size = sum(r[k]["people"] for k in ("train", "test"))
    for kind in ("change", "magnitude"):
        if (
            a[kind]["single"]["n"] != size
            or a[kind]["single"]["lose_both"] != w[kind]["both_negative"]
        ):
            raise ValueError("Deletion counts")
        for j, site in enumerate(("us", "italy")):
            base, extra = (s[kind][site]["mse"][q] for q in ("history", "identity"))
            for val in [
                s[kind][site]["gain"],
                a[kind][site]["actual"],
                w[kind]["actual"][j],
            ]:
                if not same(val, 100 * (1 - extra / base)):
                    raise ValueError("Independent estimates disagree")
    if not same(
        w["transformed"]["actual"], [r["gain"]["identity"], r["reverse"]["identity"]]
    ):
        raise ValueError("Transformed gain")
    if (
        not same(t["seeds"][0]["dropped"], w["change"]["single_reversal"])
        or len(t["seeds"]) != 21
    ):
        raise ValueError("Fold sensitivity")
    if len(t["curve"]) != 101 or t["curve"][0] != [[0.0, 0.0], [0.0, 0.0]]:
        raise ValueError("Weight curve")
    for j in [0, 1]:
        if abs(t["curve"][-1][j][1] - w["change"]["single_reversal"][j]) > 1e-6:
            raise ValueError("Wrong curve endpoint")
    for site in ("us", "italy"):
        p = ensemble[site]
        for extra, base in pool.BASE.items():
            if not same(p["gain"][extra], 100 * (1 - p["mse"][extra] / p["mse"][base])):
                raise ValueError("Ensemble score mismatch")
    if not same(
        ensemble["us"]["reduced"]["identity"], ensemble["us"]["worst"]["identity"]
    ):
        raise ValueError("Removal mismatch")
    for k in pool.BASE:
        d = paired[k]
        if not same(
            d["original"], [ensemble[site]["gain"][k] for site in ("us", "italy")]
        ) or not same(
            d["check_omission"],
            [ensemble[site]["reduced"][k] for site in ("us", "italy")],
        ):
            raise ValueError("Paired refit disagrees with pooled run")
        for suffix in ["test", "both"]:
            if (
                d["one_" + suffix]["count"] != size
                or d["pair_" + suffix]["count"]
                != r["train"]["people"] * r["test"]["people"]
            ):
                raise ValueError("Unexpected removal count")
        if not same(d["pair_test"]["minimum"], ensemble["joint"][k]["worst"]):
            raise ValueError("Fixed-model check")
    if view.render() != (HERE / "demo.html").read_text():
        raise ValueError("Demo mismatch")
    return archives


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    saved = check()
    print("Plans, scores, deletion checks and demo match the archive.")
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
