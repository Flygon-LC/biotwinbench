"""Cross-assay positive control on the HG002 reference material."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from biotwinbench.simulators.telomere_matched import contrast_predict
from studies.telomere.kinetics.sources import figure

from .study import HERE, LABELS, sanchez, verify

LOCK = "1b1591ce2f146a0f6418736e9f76fd84d959391d30afe17e82dab73284e80c25"
BLOCK = (
    "Fig. 3.xlsx",
    139196210,
    3246801,
    "8a4120bd4c7f6ac287e84ccd5c1816f0172335801f4d692b3dd623b206c5ca21",
    "34a3e4df2af9f4fa64a3ff43e95d754bd49fb06cc2b027b8c11f7c33e9e644c2",
)


def load_pairs(folder, download):
    first = defaultdict(list)
    second = defaultdict(list)
    book = load_workbook(
        figure(folder, download, BLOCK), read_only=True, data_only=True
    )
    try:
        for row in book["Fig. 3"].iter_rows(min_row=2, values_only=True):
            hap, chrom, _, arm = row[4:]
            if not chrom or not arm:
                continue
            if hap not in ("PATERNAL", "MATERNAL"):
                raise ValueError("Parent label")
            first[chrom[3:] + arm.lower() + hap[0]].append(row[2])
    finally:
        book.close()
    book = sanchez(folder, download)
    try:
        for k, value in book["HG002_AlleleSpecific"].iter_rows(
            min_row=3, values_only=True
        ):
            if k:
                second[k[3:]].append(value)
    finally:
        book.close()
    return [
        [tuple(np.array(a[key + c], float) for c in "PM") for key in LABELS]
        for a in (first, second)
    ]


def prepare(pair, depth=5, median=False, omit=False):
    x, y, groups = [], [], []
    for key, src, dst in zip(LABELS, *pair, strict=True):
        g = int(key[:-1])
        if (omit and g == 1) or min(map(len, src + dst)) < depth:
            continue
        if any((~np.isfinite(a) | (a <= 0)).any() for a in src + dst):
            raise ValueError("Bad lengths")
        fn = np.median if median else np.mean
        pool = np.concatenate(src)
        x.append(
            [
                key[-1] == "p",
                np.log(pool.mean()),
                np.log(pool.std()),
                np.log(len(pool)),
                np.log(len(src[0]) / len(src[1])),
                np.log(fn(src[0]) / fn(src[1])),
            ]
        )
        y.append([[np.log(fn(a)) for a in side] for side in [src, dst]])
        groups.append(g)
    return np.array(x), np.array(y), np.array(groups)


def loss(x, levels, g):
    actual = levels[:, 1, 0] - levels[:, 1, 1]
    pred = contrast_predict(x, actual, g)
    errors = {k: (v - actual) ** 2 for k, v in pred.items()}
    # Center each profile on the training chromosomes, retaining the held-out shift.
    diff = levels[:, 0].mean(1) - levels[:, 1].mean(1)
    middle = (diff - np.array([diff[g != i].mean() for i in g])) ** 2
    errors["paired"] = middle + errors["fixed"] / 4
    errors["pooled"] = middle + errors["zero"] / 4
    return errors


def summarize(x, levels, g, primary=False):
    keys = np.unique(g)
    y = levels[:, 1, 0] - levels[:, 1, 1]
    z = x[:, -1]
    groups = keys[:, None] == g
    products = groups @ (y * z)
    null = np.zeros(1)
    for a in products:
        null = np.r_[null + a, null - a]
    rng = np.random.default_rng(84345)
    cross = np.zeros(9999)
    for side in [0, 1]:
        mask = x[:, 0] == side
        cross += rng.permuted(np.tile(z[mask], (9999, 1)), axis=1) @ y[mask]
    errors = loss(x, levels, g)
    result = {
        "ends": len(y),
        "chromosomes": len(keys),
        "correct": int((z * y > 0).sum()),
        "flip": np.mean(null >= z @ y - 1e-12),
        "shuffle": (1 + int((cross >= z @ y - 1e-12).sum())) / 10000,
        "rmse": {k: np.sqrt(v.mean()) for k, v in errors.items()},
    }
    w = rng.multinomial(len(keys), np.ones(len(keys)) / len(keys), size=20000) @ groups
    if primary:
        drops = [loss(x[g != i], levels[g != i], g[g != i]) for i in keys]
    for k, b in errors.items():
        if k in ("fixed", "paired"):
            continue
        name = "paired" if k == "pooled" else "fixed"
        a = errors[name]
        rec = {
            "gain": 100 * (1 - a.sum() / b.sum()),
            "bounds": np.percentile(
                100 * (1 - (w @ a) / (w @ b)), [2.5, 97.5]
            ).tolist(),
        }
        if primary:
            kdrop = [100 * (1 - v[name].sum() / v[k].sum()) for v in drops]
            rec["drop"] = [min(kdrop), max(kdrop)]
        result[k] = rec
    return result


def run(pair):
    verify((HERE / "COPY.md").read_bytes(), LOCK)
    r = {}
    for k, args in [
        ("primary", {}),
        ("reverse", {}),
        ("median", {"median": True}),
        ("depth", {"depth": 10}),
        ("omit1", {"omit": True}),
    ]:
        r[k] = summarize(
            *prepare(pair[::-1] if k == "reverse" else pair, **args),
            primary=k == "primary",
        )
    return json.loads(
        json.dumps(r, allow_nan=False), parse_float=lambda x: round(float(x), 9)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    v = run(load_pairs(p.parse_args().folder, False))
    (HERE / "copies.json").write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
