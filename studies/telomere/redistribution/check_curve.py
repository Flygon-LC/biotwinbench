"""Exact calibration ceiling from a local CSV. Python standard library only.

Expect four columns named source_before,source_after,target_before,target_after.
Each row represents a different person. Use the same units within each assay.
The printed comparison is descriptive, with full access to the target changes.
"""

import argparse
import csv
from fractions import Fraction as Q
from pathlib import Path

FIELDS = ["source_before", "source_after", "target_before", "target_after"]


def records(path, nettle=False):
    with path.open(newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        if not nettle:
            if r.fieldnames != FIELDS:
                raise ValueError("Expected four columns in the documented order")
            return [[Q(row[k]) for k in FIELDS] for row in r]
        table = {}
        for row in r:
            v = table.setdefault(row["Person"], {})
            if row["Time"] in v:
                raise ValueError("Repeated visit")
            v[row["Time"]] = [Q(row[k]) for k in ("qPCR", "TRF.Mean")]
        if len(table) != 20 or any(set(z) != {"1", "2"} for z in table.values()):
            raise ValueError("Unexpected structure for the Nettle example")
        return [[v[t][i] for i in (0, 1) for t in ("1", "2")] for v in table.values()]


def inner(a, b):
    return sum((p * q for p, q in zip(a, b, strict=True)), Q(0))


def linear_system(a, b):
    """Solve a small positive definite Gram system by exact elimination."""
    z = [list(row) + [target] for row, target in zip(a, b, strict=True)]
    n = len(z)
    for j in range(n):
        for i in range(j + 1, n):
            factor = z[i][j] / z[j][j]
            if factor:
                for k in range(j, n + 1):
                    z[i][k] -= factor * z[j][k]
    x = [Q(0)] * n
    for j in reversed(range(n)):
        x[j] = (z[j][-1] - inner(z[j][j + 1 : n], x[j + 1 :])) / z[j][j]
    return x


def minimum(cols, y):
    """Active set search, then verify the projection using exact inequalities."""
    active = []
    w = {}
    while True:
        residual = [
            v - sum((cols[i][k] * w[i] for i in active), Q(0)) for k, v in enumerate(y)
        ]
        corr = [inner(c, residual) for c in cols]
        if max(corr, default=0) <= 0:
            if min(w.values(), default=0) < 0 or inner(residual, y) != inner(
                residual, residual
            ):
                raise ArithmeticError("Optimality check failed")
            return inner(residual, residual)
        enter = corr.index(max(corr))
        active.append(enter)
        w[enter] = Q(0)
        while True:
            gram = [[inner(cols[i], cols[j]) for j in active] for i in active]
            u = dict(
                zip(
                    active,
                    linear_system(gram, [inner(cols[i], y) for i in active]),
                    strict=True,
                )
            )
            if min(u.values()) > 0:
                w = u
                break
            step = min(
                w[i] / (w[i] - u[i]) for i in active if u[i] <= 0 and w[i] > u[i]
            )
            w = {i: w[i] + step * (u[i] - w[i]) for i in active}
            active = [i for i in active if w[i] > 0]
            w = {i: w[i] for i in active}


def analyze(data, offset=False):
    if len(data) < 2 or any(len(row) != 4 for row in data):
        raise ValueError("Need paired readings")

    def adjusted(v):
        avg = sum(v, Q(0)) / len(v) if offset else Q(0)
        return [a - avg for a in v]

    y = [Q(c) - Q(d) for a, b, c, d in data]
    mu = sum(y, Q(0)) / len(y)
    constant = sum((z - mu) ** 2 for z in y)
    if not constant:
        raise ValueError("All target changes equal")
    levels = sorted({v for a, b, _, _ in data for v in (a, b)})
    cols = [
        adjusted([Q(int(a > threshold) - int(b > threshold)) for a, b, _, _ in data])
        for threshold in levels[:-1]
    ]
    err = minimum(cols, adjusted(y))
    return {
        "n": len(y),
        "opposite": sum((a - b) * (c - d) < 0 for a, b, c, d in data),
        "ratio": err / constant,
        "sse": err,
        "mean_sse": constant,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--nettle",
        action="store_true",
        help="Read the published empirical data file in its original layout",
    )
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--offset", action="store_true", help="Allow a common offset in the changes"
    )
    args = parser.parse_args()
    try:
        data = records(args.file, args.nettle)
        if args.reverse:
            data = [x[2:] + x[:2] for x in data]
        result = analyze(data, args.offset)
    except (KeyError, ValueError, TypeError, OSError, ZeroDivisionError, csv.Error):
        parser.error(
            "Check the CSV layout, distinct target changes and numeric paired readings"
        )
    print(f"{result['n']} pairs, {result['opposite']} opposite directions")
    print("Best conversion SSE / mean-change SSE =", result["ratio"])
    print(f"Best in-sample reduction = {float(1 - result['ratio']):.3%}")
    print("Full target access. This is a ceiling on this file only.")


if __name__ == "__main__":
    main()
