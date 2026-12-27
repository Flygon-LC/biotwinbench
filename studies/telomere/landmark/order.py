"""Offline two-visit checker. Input CSV columns visit,value with visits 1 and 2."""

import csv
import json
import math
from argparse import ArgumentParser
from pathlib import Path


def certificate(early, late, overlap, radius=0.0):
    """Sharp individual order bounds from unlinked observation margins."""
    a, b = sorted(early), sorted(late)
    if not isinstance(overlap, int) or not 1 <= overlap <= min(len(a), len(b)):
        raise ValueError("invalid overlap")
    if not all(map(math.isfinite, a + b + [radius])) or radius < 0:
        raise ValueError("invalid readings or radius")
    result = []
    for m in range(overlap, 0, -1):
        gap, y, z = max((y - z, y, z) for y, z in zip(a[:m], b[-m:], strict=True))
        count = sum(p < y for p in a) + sum(q > z for q in b)
        if count >= m:
            raise ArithmeticError("missing pigeonhole certificate")
        result.append(
            {
                "rank": overlap - m + 1,
                "lower": gap - 2 * radius,
                "early_below": sum(p < y for p in a),
                "late_above": sum(q > z for q in b),
                "early_threshold": y,
                "late_threshold": z,
            }
        )
    return result


def summary(early, late, overlap, radius=0.0):
    rows = certificate(early, late, overlap, radius)
    upper = certificate(late, early, overlap, radius)
    return {
        "shared": overlap,
        "minimum_falls": sum(r["lower"] > 1e-12 for r in rows),
        "maximum_falls": overlap - sum(r["lower"] >= -1e-12 for r in upper),
        "largest_drop_floor": round(rows[0]["lower"], 7),
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("overlap", type=int)
    p.add_argument("--radius", type=float, default=0.0)
    args = p.parse_args()
    data = {1: [], 2: []}
    with args.file.open(encoding="utf8", newline="") as f:
        it = csv.reader(f)
        if next(it, None) != ["visit", "value"]:
            raise ValueError("expected visit,value")
        for a, v in it:
            data[int(a)].append(float(v))
    print(json.dumps(summary(data[1], data[2], args.overlap, args.radius), indent=2))
