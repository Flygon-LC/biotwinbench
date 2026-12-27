"""Calculate the four-reading shuffle benchmark entirely on this machine."""

import argparse
import csv
import json
import math
from itertools import pairwise, permutations

FIELDS = ["time1", "time2", "time3", "time4", "value1", "value2", "value3", "value4"]
WEIGHT = -0.39


def gaps(t):
    dt = [b - a for a, b in pairwise(t)]
    if len(t) != 4 or any(x <= 0 or not math.isfinite(x) for x in dt):
        raise ValueError("Times must increase")
    return dt


def moments(t, v):
    a, b, c = gaps(t)
    center = math.fsum(v) / 4
    s = math.fsum((x - center) ** 2 for x in v) / 3
    return 2 * s / a**2, 2 * s / b**2, 2 * s / c**2, 0.0, -s / (b * c)


def enumerate_orders(t, v):
    # Independent calculation using ordered differences only.
    a, b, c = gaps(t)
    trials = []
    for u, x, y, z in permutations(v):
        p, q, r = (x - u) / a, (y - x) / b, (z - y) / c
        trials.append((p * p, q * q, r * r, p * r, q * r))
    return tuple(math.fsum(col) / 24 for col in zip(*trials, strict=True))


def check(rows, verify=False):
    totals = [0.0] * 5
    n = 0
    for t, v in rows:
        if len(v) != 4 or len(t) != 4 or not all(math.isfinite(x) for x in (*t, *v)):
            raise ValueError("Four finite measurements and dates required")
        vals = moments(t, v)
        if verify:
            other = enumerate_orders(t, v)
            if not all(
                math.isclose(i, j, rel_tol=1e-9, abs_tol=1e-10 * max(vals))
                for i, j in zip(vals, other, strict=True)
            ):
                raise ArithmeticError("Enumeration mismatch")
        totals = [i + j for i, j in zip(totals, vals, strict=True)]
        n += 1
    if n < 10 or not all(math.isfinite(v) for v in totals) or min(totals[:3]) <= 0:
        raise ValueError("Need ten complete series with some within-person variation")
    out = {"series": n, "weight": WEIGHT}
    for j, key in enumerate(("separate", "shared")):
        r = totals[3 + j] / math.sqrt(totals[j]) / math.sqrt(totals[2])
        out[key] = {
            "correlation": r,
            "shuffle_gain_pct": 100 * (2 * WEIGHT * r - WEIGHT**2),
        }
    return out


def records(stream):
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != FIELDS:
        raise ValueError("Incorrect header")
    for values in rows:
        if len(values) != 8:
            raise ValueError("Wrong number of columns")
        row = list(map(float, values))
        yield row[:4], row[4:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "file", nargs="?", help="Local CSV with four times followed by four readings"
    )
    p.add_argument(
        "--verify", action="store_true", help="Also check all 24 orders per series"
    )
    a = p.parse_args()
    try:
        if a.file:
            with open(a.file, encoding="utf-8-sig", newline="") as stream:
                out = check(records(stream), a.verify)
        else:
            out = check(
                [([0, 1, 2, 3], [i, i + 1, i + 4, i + 2]) for i in range(15)], a.verify
            )
            out["synthetic"] = True
    except (ValueError, OSError, ArithmeticError, csv.Error):
        p.error(
            "Check the CSV format, positive gaps, numeric scale and sample requirements in README.md."
        )
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
