"""Pair profiles across two studies without using shared reference arm effects."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_inheritance import EndModel

from .evaluate import HERE, clean, comparisons, offset
from .refit import refits
from .sources import load
from .transfer import family_tables

PLAN = "c290c127a44597fb9fd34599f4d75a991adf3076534a6c89e44439e361f637db"


def aligned(model, paths, groups, role="Mother"):
    rows = []
    for t in paths:
        if t.second is None or t.third is None:
            continue
        family = [
            [y for a, n, y, v in groups[1, r] if a == t.arm] for r in (role, "Daughter")
        ]
        if not all(family):
            continue
        anchor, base = model.means[t.arm, "mother"]
        rows.append(
            [
                t.number,
                float(t.side == "q"),
                float(t.origin == "father"),
                anchor,
                base,
                t.second,
                t.third,
                *map(np.mean, family),
            ]
        )
    return np.array(rows)


def rank(x):
    return (x[:, None] > x).sum(axis=1) + 0.5 * (x[:, None] == x).sum(axis=1)


def pairing(x, y, chrom, slope, calibrate=False):
    x = x - x.mean()
    y = y - y.mean()
    models = {"linked": slope * x, "zero": np.zeros_like(x), "reversed": -slope * x}
    if calibrate:
        models = {k: offset(v, y, chrom) for k, v in models.items()}
    result = comparisons(y, models, chrom, [("linked", "zero"), ("linked", "reversed")])
    sums = np.zeros(1)
    for k in np.unique(chrom):
        sums = np.concatenate([sums, sums + x[chrom == k] @ y[chrom == k]])
    # Sign flips compare inner products of fixed centered profiles.
    result["alignment_tail"] = float(np.mean(sums <= 1e-6))
    result["r"] = np.corrcoef(x, y)[0, 1]
    return result


def checks(rows, slope):
    chrom, q, _, _, _, p1, c1, p2, c2 = rows.T
    x = p1 - p2
    y = c1 - c2
    paired = []
    for k in np.unique(chrom):
        idx = np.flatnonzero(chrom == k)
        if len(idx) == 2:
            i, j = idx[np.argsort(q[idx])]
            paired.append([x[i] - x[j], y[i] - y[j], k])
    result = {
        "centered": pairing(x, y, chrom, slope),
        "differences": pairing(*np.array(paired).T, slope),
        "rank": pairing(rank(p1) - rank(p2), rank(c1) - rank(c2), chrom, slope),
        "offset": pairing(x, y, chrom, slope, True),
    }
    return result


def study(directory):
    if hashlib.sha256((HERE / "SPECIFICITY.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Plan mismatch")
    train, paths = load(directory)
    groups = family_tables(directory)
    model = EndModel.fit(train)
    rows = aligned(model, paths, groups)
    chrom, q, gf, anchor, base, p1, c1, p2, c2 = rows.T
    k = model.slope
    valid = (q != 0) | ~np.isin(chrom, [13, 14, 15, 21, 22])
    out = {
        "plan": PLAN,
        "main": checks(rows, k),
        "drop_short": checks(rows[valid], k),
        "second_father": checks(aligned(model, paths, groups, "Father"), k),
    }
    for name, y, ours, theirs in [("pedigree", c1, p1, p2), ("second", c2, p2, p1)]:
        fits = {
            label: offset(base + k * (v - anchor), y, chrom)
            for label, v in [("matched", ours), ("other", theirs)]
        }
        out[name] = comparisons(y, fits, chrom, [("matched", "other")])
    xx = np.column_stack([anchor, base, gf, q])
    for name in ["linear", "quadratic"]:
        y = c1 - c2
        x = p1 - p2
        scores = refits(xx, y, chrom, x, k * x, name == "quadratic")
        out[name] = comparisons(
            y,
            dict(zip(["base", "linked", "free"], scores)),
            chrom,
            [("linked", "base"), ("free", "base"), ("linked", "free")],
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    result = json.dumps(clean(study(opts.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "specificity.json"
    if opts.check:
        if result != path.read_text():
            raise SystemExit("Specificity changed")
        print("Specificity checks match.")
    else:
        path.write_text(result)
