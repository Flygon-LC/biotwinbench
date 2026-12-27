"""Exact within-chromosome specificity and a display of held-out predictions."""

import argparse
import json
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_age_map import fractional, nested
from studies.telomere.inheritance.evaluate import clean

from .sources import ARMS, HERE, sources

PLAN = "fa8dd187a673b6105ebda7c475a4620f121b74b9fd63951f8faa08230c9feb77"


def swaps(x, y, c):
    # Each swap preserves the calibration sums for every outer fold.
    pred = fractional(x, y, c)
    sums = np.zeros(1)
    agree = total = 0
    for k in np.unique(c):
        ids = np.flatnonzero(c == k)
        if len(ids) == 1:
            continue
        i, j = ids
        delta = 2 * (pred[i] - pred[j]) * (y[i] - y[j])
        sums = np.concatenate([sums, sums + delta])
        agree += int(delta > 0)
        total += int(delta != 0)
    return {
        "assignments": len(sums),
        "as_good": int((sums <= 1e-10).sum()),
        "fraction": np.mean(sums <= 1e-10),
        "wins": agree,
        "untied": total,
        "sign_tail": sum(comb(total, j) for j in range(agree, total + 1)) / 2**total,
    }


def study(folder):
    if sha256((HERE / "PAIR.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Changed pair plan")
    d = sources(folder)
    c, x, y = d["chrom"], d["child"], -d["age"][:, 5]
    alt = {}
    for k in np.unique(c):
        ok = c != k
        if sum(~ok) == 2:
            alt[str(k)] = swaps(x[ok], y[ok], c[ok])["fraction"]
    model = fractional(x, y, c)
    shape = nested(d["anatomy"], y, c, True)
    line = np.array(
        [
            np.polyval(np.polyfit(x[c != k], y[c != k], 1), v)
            for k, v in zip(c, x, strict=True)
        ]
    )
    means = fractional(np.ones_like(x), y, c)
    return {
        "plan": PLAN,
        "paired": swaps(x, y, c),
        "without": alt,
        "plot": {
            a[3:]: [round(v[i], 4) for v in [y, model, shape, line, means]]
            for i, a in enumerate(ARMS)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = json.dumps(clean(study(args.directory)), indent=2, allow_nan=False) + "\n"
    path = HERE / "pairs.json"
    if args.check:
        if path.read_text() != text:
            raise SystemExit("Pair test changed")
        print("End assignment tests match.")
    else:
        path.write_text(text)
