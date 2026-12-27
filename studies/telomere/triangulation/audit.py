"""Offline precision check on 3–150 rows. CSV with ratio,target,prediction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_triangulation import order_bound


def verify(q, y, pred, decimals=2):
    if not 0 <= decimals <= 6:
        raise ValueError("use 0 to 6 decimal places")
    a = np.array([q, y, pred], float)
    if a.ndim != 2 or not 3 <= a.shape[1] <= 150 or not np.isfinite(a).all():
        raise ValueError("expected 3 to 150 finite rows")
    u = 10**decimals
    x = np.rint(a[0] * u)
    if np.max(abs(a[0] * u - x)) > 1e-7:
        raise ValueError("unexpected precision")
    y = a[1]
    mse = np.mean((a[2] - y) ** 2)

    def bound(k):
        b = order_bound(x[:, None], y, separation=k)
        if b["lower"] > mse + 1e-9:
            return b["lower"], False
        if b["upper"] <= mse + 1e-9:
            return b["upper"], True
        raise ArithmeticError("unresolved precision")

    report = {
        "rows": len(x),
        "model_mse": mse,
        "floor": bound(0)[0],
        "favorable_ties": bound(1)[0],
    }
    if bound(0)[1]:
        return dict(report, already_possible=True)
    gaps = np.unique(np.abs(x[:, None] - x[None, :]))
    left, right = 0, len(gaps) - 1
    while left < right:
        mid = (left + right) // 2
        if bound(gaps[mid] + 1)[1]:
            right = mid
        else:
            left = mid + 1
    g = gaps[left]
    return dict(
        report,
        already_possible=False,
        needs_radius_above=g / (2 * u),
        at_radius=bound(g)[0],
        just_above=bound(g + 1)[0],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--decimals", type=int, default=2)
    a = parser.parse_args()
    with a.csv.open(encoding="utf8", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["ratio", "target", "prediction"]:
            raise ValueError("expected ratio,target,prediction")
        cols = list(zip(*rows, strict=True))
    if len(cols) != 3:
        raise ValueError("expected three columns")
    print(json.dumps(verify(*cols, decimals=a.decimals), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
