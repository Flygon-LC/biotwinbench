"""Reproduce the six-pair chromosome-end comparison."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_endmap import (
    CONTROLS,
    compare,
    evaluate,
    gain,
    specificity,
)
from studies.telomere.inheritance.evaluate import clean

from .sources import ARMS, HERE, load

PLAN = "17c6c4fbff287435ccc69a662ff111a77f4298f53a1ba51250f183b6f33bd4e6"


def score(pair, reference, count=20, column=1, exclude=False):
    mask = pair[:, :, :, 0].min(axis=(0, 1)) >= count
    if exclude:
        mask &= np.array(
            [a not in ("chr13p", "chr14p", "chr15p", "chr21p", "chr22p") for a in ARMS]
        )
    indices = np.flatnonzero(mask)
    x, y = np.log(pair[:, :, :, column])
    depth = np.log(pair[0, :, :, 0])
    template = np.log(reference)
    mse, recall = evaluate(x, depth, template, indices, y)
    checks = specificity(x[:, indices], y[:, indices])
    tests = compare(mse)
    extra = gain(mse["matched_quadratic"], mse["quadratic"])
    out = {
        "ends": len(indices),
        "mse": {k: v.mean() for k, v in mse.items()},
        "shortest": recall,
        "specificity": checks,
        "vs": tests,
        "quadratic_gain": extra,
    }
    if count == 20 and column == 1 and not exclude:
        cuts = []
        for h in range(len(x)):
            keep = np.arange(len(x)) != h
            sub, _ = evaluate(x[keep], depth[keep], template, indices, y[keep])
            cuts.append([gain(sub["matched"], sub[k]) for k in CONTROLS])
        out["omission_ranges"] = {
            k: [min(c), max(c)]
            for k, c in zip(CONTROLS, zip(*cuts, strict=True), strict=True)
        }
        out["passed"] = bool(
            len(indices) == 22
            and all(
                tests[k]["gain"] >= 5
                and tests[k]["wins"] >= 5
                and tests[k]["paired"][0] > 0
                for k in CONTROLS
            )
            and extra > 0
            and max(checks["arm_p"], checks["donor_p"]) <= 0.05
        )
    return out


def study(directory, download=False):
    if sha256((HERE / "PLAN.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed plan")
    pair, reference = load(directory, download)
    return {
        "plan": PLAN,
        "pairs": pair.shape[1],
        "main": score(pair, reference),
        "ten": score(pair, reference, 10),
        "five": score(pair, reference, 5),
        "all": score(pair, reference, 1),
        "median": score(pair, reference, column=2),
        "non_acrocentric_p": score(pair, reference, exclude=True),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    body = (
        json.dumps(clean(study(opt.directory, opt.download)), indent=2, allow_nan=False)
        + "\n"
    )
    dest = HERE / "results.json"
    if opt.check:
        if dest.read_text() != body:
            raise SystemExit("End comparison changed")
        print("End comparison matches.")
    else:
        dest.write_text(body)
