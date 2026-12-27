"""Offline external replication of the paired rank comparison. Python standard library only."""

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

PIN = "5a5f1e4bbc4b82dbe6c7aec7df43f25e0458c209e5ff155f1f7766ca85b82c15"
FILE = Path(__file__).with_name("map.json")


def frozen():
    raw = FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Unexpected reference map")
    return json.loads(raw)


def ranks(x):
    return [sum(y < v for y in x) + 0.5 * sum(y == v for y in x) for v in x]


def validate(x):
    if x is None:
        return
    if (
        not isinstance(x, list)
        or len(x) != 2
        or type(x[1]) is not int
        or x[1] < 1
        or type(x[0]) not in (int, float)
        or not 0 < x[0] < math.inf
    ):
        raise ValueError("Expected null or [positive mean, positive integer count]")


def score(data):
    m = frozen()
    if (
        not isinstance(data, dict)
        or set(data) != {"arms", "pairs"}
        or not isinstance(data["arms"], list)
        or len(data["arms"]) != len(m)
        or not all(isinstance(k, str) for k in data["arms"])
        or set(data["arms"]) != set(m)
        or not isinstance(data["pairs"], list)
    ):
        raise ValueError("Expected the complete 38-arm schema")
    scores = []
    for pair in data["pairs"]:
        if not isinstance(pair, dict) or set(pair) != {"fibroblast", "ipsc"}:
            raise ValueError("Unexpected fields")
        a, b = pair["fibroblast"], pair["ipsc"]
        if not all(isinstance(x, list) and len(x) == 38 for x in (a, b)):
            raise ValueError("Need two 38-position lists")
        for x in a + b:
            validate(x)
        use = [
            i
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            if x and y and min(x[1], y[1]) >= 20
        ]
        if len(use) < 20:
            continue
        columns = zip(*(m[data["arms"][i]] for i in use), strict=True)
        ref = ranks([sum(v) for v in zip(*(ranks(c) for c in columns), strict=True)])
        scores.append(
            tuple(
                statistics.correlation(ref, ranks([z[i][0] for i in use]))
                for z in (a, b)
            )
        )
    n = len(scores)
    if n < 6:
        raise ValueError("Need at least six eligible pairs for the aggregate check")
    diffs = [a - b for a, b in scores]
    rng = random.Random(7613)
    draws = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(5000))
    wins = sum(x > 0 for x in diffs)
    losses = sum(x < 0 for x in diffs)
    count = wins + losses
    # Exact two-sided binomial sign test, dropping ties. Separate from the audit's swap test.
    p = min(
        1.0,
        2 * sum(math.comb(count, i) for i in range(min(wins, losses) + 1)) / (2**count),
    )
    return {
        "reference_sha256": PIN,
        "included": n,
        "excluded": len(data["pairs"]) - n,
        "fibroblast": statistics.fmean(a for a, b in scores),
        "ipsc": statistics.fmean(b for a, b in scores),
        "mean_gap": statistics.fmean(diffs),
        "paired_95": [draws[124], draws[4874]],
        "positive": wins,
        "ties": n - count,
        "sign_p": p,
    }


def example():
    rng = random.Random(243)
    samples = [
        {
            "fibroblast": [[rng.randrange(2000, 8000), 30] for _ in range(38)],
            "ipsc": [[rng.randrange(3000, 9000), 25] for _ in range(38)],
        }
        for _ in range(12)
    ]
    return {"arms": list(frozen()), "pairs": samples}


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument(
        "--example", action="store_true", help="Emit synthetic input only"
    )
    actions.add_argument("--input", type=Path, help="Local JSON file")
    opt = p.parse_args()
    try:
        answer = (
            example()
            if opt.example
            else score(json.loads(opt.input.read_bytes(), object_pairs_hook=unique))
        )
        print(json.dumps(answer, allow_nan=False, indent=2))
    except (ValueError, TypeError, OverflowError, RecursionError, OSError):
        p.error(
            "Unable to score. Check map, fields, numeric values, sample variation and coverage eligibility."
        )
