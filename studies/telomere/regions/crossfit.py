"""Cross-fit both endpoints of every same-container contrast."""

import argparse
import hashlib
import json
from dataclasses import replace
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_regions import SITES, RegionalSignal
from biotwinbench.simulators.tissue_telomeres import Calibration
from studies.telomere.tissues.evaluate import clean
from studies.telomere.tissues.sources import LABELS, load
from studies.telomere.tissues.transfer import EXTERNAL

from .containers import compute, describe, disjoint, losses, records, weights
from .evaluate import HERE
from .strata import interval

PLAN = "462395e1de58840fbd5c6b95e7685529a6868d36459cfc240cbbc46f5029bda5"


def subsets(rows, folds, i, j):
    training = [k for k, f in enumerate(folds) if f not in (i, j)]
    train, held = [], []
    for r in rows:
        a, b = sorted(folds[k] for k in r.donors)
        if (a, b) == (i, j):
            held.append(r)
        elif a not in (i, j) and b not in (i, j):
            train.append(r)
    return training, train, held


def assess(rows, err, unscaled):
    sites = {}
    for k in SITES:
        idx = np.array([k not in r.sites for r in rows])
        sub = [r for r in rows if k not in r.sites]
        a, b = np.average(err[idx, :2], weights=weights(sub), axis=0)
        sites[k] = 100 * (1 - b / a)
    perm = np.random.default_rng(12501).permutation(len(rows))
    raw = np.average(unscaled, weights=weights(rows), axis=0)
    return {
        **describe(rows, err),
        "disjoint": disjoint(rows),
        "random": disjoint([rows[i] for i in perm]),
        "raw_gain": 100 * (1 - raw[1] / raw[0]),
        "leave_site": sites,
        **{k: compute(rows, err, k) for k in ["donor", "container"]},
    }


def study(folder, *, direction=False):
    if hashlib.sha256((HERE / "CROSSFIT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan changed")
    follow = "9498a6543c854722dc50456d695db57269277e6a99c7582a395dfd3490f65584"
    if hashlib.sha256((HERE / "SUBSETS.md").read_bytes()).hexdigest() != follow:
        raise ValueError("Changed subgroup plan")
    tr, folds, te, keys = load(folder, labels={**LABELS, **EXTERNAL}, with_keys=True)
    folds += [
        int.from_bytes(
            hashlib.sha256(("telo-pair-1/" + k).encode()).digest()[1:5], "big"
        )
        % 5
        for k in keys
    ]
    ds = tr + te

    # Build the pairing inventory with unit scales and no demographic coefficients.
    class Identity:
        scales = dict.fromkeys(SITES, 1.0)

        def residual(self, d, s):
            return d.readings[s][1]

    inventory = records(ds, dict.fromkeys(SITES, Identity()), False)
    pairs = []
    for i, j in combinations_with_replacement(range(5), 2):
        train, src, dst = subsets(inventory, folds, i, j)
        people = [ds[h] for h in train]
        cal = Calibration.fit(people, True, SITES)
        rho = RegionalSignal.learn(people, cal).common
        for row in src + dst:
            a, b = (ds[k] for k in row.donors)
            row.baseline = np.array(
                [
                    (cal.baseline(a, s) - cal.baseline(b, s)) / cal.scales[s]
                    for s in row.sites
                ]
            )
            row.observed = np.array(
                [
                    (a.readings[s][1] - b.readings[s][1]) / cal.scales[s]
                    for s in row.sites
                ]
            )
            row.residual = np.array(
                [cal.residual(a, s) - cal.residual(b, s) for s in row.sites]
            )
        err, _ = losses(src, dst, rho, direction=direction)
        for row, e in zip(dst, err, strict=True):
            a, b = (ds[k] for k in row.donors)
            x = np.array([a.readings[s][1] - b.readings[s][1] for s in row.sites])
            # Retain each row's held-out residuals before another fold fits it.

            pairs.append(
                (replace(row), e, [np.mean(x * x), np.mean((x - 0.15 * x[::-1]) ** 2)])
            )
    if len(pairs) != len(inventory):
        raise ValueError("Incorrect coverage")
    pairs.sort(key=lambda p: p[0].donors)
    if direction:
        return [p[0] for p in pairs], np.stack([p[1] for p in pairs])
    result = {"plan": PLAN, "donors": len(ds)}
    for name, strict in [("all", False), ("age_sex", True)]:
        rows, err, raw = zip(
            *(p for p in pairs if not strict or not p[0].z[:2].any()), strict=True
        )
        result[name] = assess(rows, np.stack(err), np.array(raw))
        if not strict:
            result["subsets"] = {
                "plan": follow,
                **{
                    axis: interval(rows, np.stack(err), axis)
                    for axis in ["donor", "container"]
                },
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    body = json.dumps(clean(study(args.directory)), allow_nan=False, indent=2) + "\n"
    path = HERE / "crossfit.json"
    if args.check:
        if body != path.read_text():
            raise SystemExit("Crossfit comparison changed")
        print("Crossfit checks pass.")
    else:
        path.write_text(body)
