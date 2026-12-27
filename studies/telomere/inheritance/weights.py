"""Post-scoring analysis of a continuum of family-held-out rank rules."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from biotwinbench.simulators.telomere_order import standardized_ranks

from .evaluate import HERE, clean
from .orders import development
from .rank_sources import load_pairs

PLAN = "952369093c365e1f16395d48094df26299bbd8afd43c5818cb0b197f0fc4dcef"


def interval(rows):
    """Boundary values for simultaneous strict improvement. Ties excluded."""
    lo, hi = 0.0, 1.0
    for a, b, c, control in rows:
        if a < 0:
            raise ValueError("Expected convex loss")
        if a < 1e-14:
            if abs(b) > 1e-10:
                raise ValueError("Unexpected linear term")
            if c >= control - 1e-10:
                return None
            continue
        disc = b * b - 4 * a * (c - control + 1e-10)
        if disc <= 0:
            return None
        lo = max(lo, (-b - np.sqrt(disc)) / (2 * a))
        hi = min(hi, (-b + np.sqrt(disc)) / (2 * a))
    return [lo, hi] if hi > lo else None


def describe(rows):
    a, b, c, control = np.asarray(rows).T
    best = np.clip(-b / (2 * np.where(a > 0, a, 1)), 0, 1)

    def gains(w):
        mse = c + b * w + a * w**2
        return {
            "family_pct": list(100 * (1 - mse / control)),
            "overall_pct": 100 * (1 - mse.sum() / control.sum()),
            "mse": list(mse),
        }

    return {
        "abc_control": [list(row) for row in rows],
        "all_three": interval(rows),
        "start": gains(0.0),
        "middle": gains(0.5),
        "end": gains(1.0),
        "optimistic": gains(best),
    }


def curve(pairs, slope, group="both", equal_pairs=False):
    # For standardized rank vectors squared loss for slope s is 1 - 2rs + s².
    rs = np.array(
        [
            np.mean(standardized_ranks(p.parent) * standardized_ranks(p.target))
            for p in pairs
        ]
    )
    counts = Counter(p.family for p in pairs)
    weights = np.array([1 if equal_pairs else 1 / counts[p.family] for p in pairs])
    strata = np.array(
        [getattr(p, group if group != "external" else "both") for p in pairs]
    )
    rows = []
    for family in (1, 2, 3):
        test = np.array([p.family == family for p in pairs])

        def fit(mask):
            return np.average(rs[mask], weights=weights[mask])

        pooled = fit(~test)
        start = pooled if group != "external" else slope
        if group == "external":
            end = slope * (~strata[test])
        else:
            end = np.array([fit((~test) & (strata == s)) for s in strata[test]])
        delta = end - start
        r = rs[test]
        rows.append(
            [
                np.mean(delta**2),
                2 * np.mean((start - r) * delta),
                1 + start**2 - 2 * np.mean(r) * start,
                1 + pooled**2 - 2 * np.mean(r) * pooled,
            ]
        )
    return describe(rows)


def study(directory):
    if hashlib.sha256((HERE / "WEIGHT.md").read_bytes()).hexdigest() != PLAN:
        raise ValueError("Weight plan changed")
    slope = development(directory)[0].slope
    pairs, _ = load_pairs(directory)
    results = {
        "plan": PLAN,
        "full": {
            mode: curve(pairs, slope, mode)
            for mode in ("both", "parent_carrier", "maternal", "external")
        },
    }
    for label, group in [
        ("equal_pairs", pairs),
        ("carrier_children", [p for p in pairs if p.child_carrier]),
    ] + [
        (f"omit_sibling_{i}", [p for p in pairs if p.family != 3 or p.child != i])
        for i in range(1, 6)
    ]:
        results[label] = {}
        for mode in results["full"]:
            report = curve(group, slope, mode, label == "equal_pairs")
            results[label][mode] = {k: report[k] for k in ("all_three", "middle")}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    output = json.dumps(clean(study(opts.directory)), indent=2, allow_nan=False) + "\n"
    dest = HERE / "weights.json"
    if opts.check:
        if output != dest.read_text():
            raise SystemExit("Weight checks changed")
        print("Weight checks match.")
    else:
        dest.write_text(output)
