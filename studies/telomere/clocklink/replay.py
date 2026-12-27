"""Rebuild aggregate transfer diagnostics from two pinned public workbooks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators import telomere_clocklink as model

from . import sources

HERE = Path(__file__).resolve().parent
PLAN = "91164dd2612012ee74062ea2b2fd8e3f55d9b8c8e9d972ce45f286669447b227"


def compare(errors, group, name="linked"):
    _, ix = np.unique(group, return_inverse=True)
    n = ix.max() + 1
    weights = np.random.default_rng(22035).multinomial(n, np.full(n, 1 / n), size=2000)

    def sums(e):
        out = np.zeros((n, e.shape[1]))
        np.add.at(out, ix, e**2)
        return out

    a = sums(errors[name])
    result = {}
    for k, e in errors.items():
        if k == name:
            continue
        b = sums(e)
        diff = 100 * (1 - a.sum(0) / b.sum(0))
        boot = 100 * (1 - (weights @ a) / (weights @ b)).mean(1)
        leave = 100 * (1 - (a.sum(0) - a) / (b.sum(0) - b)).mean(1)
        result[k] = {
            "gain": diff.mean(),
            "by_outcome": diff,
            "interval": np.percentile(boot, [2.5, 97.5]),
            "min_omission": leave.min(),
            "mae_gain": 100
            * (1 - np.abs(errors[name]).mean(0) / np.abs(e).mean(0)).mean(),
        }
    return result


def evaluate(origin, destination, block, ranked=False):
    link, errors = model.predict(origin, destination, block, ranked)
    v = compare(errors, destination.group)
    return {
        "n": len(destination.group),
        "groups": len(set(destination.group)),
        "source_beta": link,
        "curve": model.curve(errors),
        "vs": v,
        "local_vs_reduced": compare(
            {k: errors[k] for k in ("reduced", "local")}, destination.group, "local"
        )["reduced"],
        "rmse": {k: np.mean(e**2, axis=0) ** 0.5 for k, e in errors.items()},
        "passes": bool(
            all(
                m["interval"][0] > 0 and m["min_omission"] > 0 and m["gain"] > 0
                for m in v.values()
            )
            and v["reduced"]["mae_gain"] > 0
        ),
    }


def build(cache, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    folder = sources.verify(cache, download)
    m = sources.read(folder / "mothers.xlsx")
    s = sources.read(folder / "sweden.xlsx")
    result = {"plan": PLAN, "sources": sources.FILES}
    if (
        sha256((HERE / "SENSITIVITY.md").read_bytes()).hexdigest()
        != "afe2371b3c4ade7bd9599ddb2de5872b06a8b9b78233c0eccc547ef24dbd6645"
    ):
        raise ValueError("sensitivity plan changed")
    for k in ["primary", "longest", "women", "rank", "early", "timing"]:
        bee = sources.mothers(m, last=k == "longest")
        if k == "early":
            keep = (bee.base[:, 2] == 0) & (bee.base[:, 3] == 0)
            bee = model.Panel(*(v[keep] for v in bee))
        if k == "timing":
            clean = [
                r
                for r in m[1:]
                if not (
                    r[7]
                    and r[1]
                    and abs(r[7] - r[1]) > 2
                    and sources.observed(r[41], r[11], r[14])
                    and sources.observed(r[43], r[13], r[16])
                )
            ]
            bee = sources.mothers([m[0], *clean])
        sat = sources.sweden(s, last=k == "longest", women=k == "women")
        result[k] = {}
        for block in model.BLOCKS:
            a = evaluate(sat, bee, block, k == "rank")
            b = evaluate(bee, sat, block, k == "rank")
            result[k][block] = {
                "BEE": a,
                "SATSA": b,
                "ceiling": model.ceiling(a["curve"], b["curve"]),
                "pass": a["passes"] and b["passes"],
            }
    return result


def encode(data):
    if isinstance(data, np.ndarray):
        return data.tolist()
    return data.item()


def compare_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            compare_json(a[k], b[k])
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b, strict=True):
            compare_json(x, y)
    elif (
        type(a) is float and type(b) is float and np.isclose(a, b, atol=1e-8, rtol=1e-8)
    ):
        return
    elif type(a) != type(b) or a != b:
        raise ValueError("Archive mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (
        json.dumps(
            build(args.cache, args.download), default=encode, allow_nan=False, indent=2
        )
        + "\n"
    )
    if args.check:
        compare_json(
            json.loads(output), json.loads((HERE / "results.json").read_text())
        )
        print(
            "Both cohorts, two transfer directions and all sensitivity results reproduced."
        )
    else:
        print(output, end="")
