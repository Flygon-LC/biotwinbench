"""Retrospective six-month response forecasts from published totals only."""

import argparse
import json
from math import log, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import binomtest

from . import sources

HERE = Path(__file__).resolve().parent


def _counts(cohort):
    n, y = (np.asarray(cohort[key]) for key in ("n", "y6"))
    if any(a.shape != (4,) or a.dtype.kind not in "iu" for a in (n, y)):
        raise ValueError("Expected four integer quartile counts")
    if np.any((n < 2) | (y < 0) | (y > n)):
        raise ValueError("Invalid quartile counts")
    return n, y


def compare(japan, nih, *, pseudo=0.5, weight=1.0):
    """Paired Brier difference. Condition on training data and test quartile sizes."""
    m, a = _counts(japan)
    n, y = _counts(nih)
    q = (a.sum() + pseudo) / (m.sum() + 2 * pseudo)
    p = weight * ((a + pseudo) / (m + 2 * pseudo)) + (1 - weight) * q

    def brier(prob):
        return float((y @ (1 - prob) ** 2 + (n - y) @ prob**2) / n.sum())

    group, pooled = brier(p), brier(np.full(4, q))
    delta = group - pooled
    # Each paired loss difference is p² − q² − 2(p − q)Y. Within each
    # quartile n times the sample variance of Y equals y(n-y)/(n-1).
    span2 = 4 * (p - q) ** 2
    se = sqrt(span2 @ (y * (n - y) / (n - 1))) / n.sum()
    normal = NormalDist().inv_cdf(0.975) * se
    bounded = sqrt(log(40) * (span2 @ n) / 2) / n.sum()
    return {
        "quartile_probabilities": p.tolist(),
        "pooled_probability": float(q),
        "quartile_brier": group,
        "pooled_brier": pooled,
        "quartile_minus_pooled": delta,
        "paired_se": float(se),
        "paired_normal_95": [delta - normal, delta + normal],
        "paired_hoeffding_95": [delta - bounded, delta + bounded],
    }


def transitions(narita):
    """Keep the table-only estimate separate from both levels of chart inference."""
    direct = {}
    for key, (yes, no) in narita["table1"].items():
        total = yes + no
        direct[key] = {
            "six_yes": yes,
            "n": total,
            "rate": yes / total,
            "wilson_95": list(binomtest(yes, total).proportion_ci(method="wilson")),
        }
    result = {"table1": direct}
    for name in ("figure2", "transposed_figure1"):
        n, early, six = (np.asarray(narita[name][k]) for k in ("n", "y3", "y6"))
        # Table 1 reports zero losses, so every early responder is also a six-month responder.
        if (
            np.any((early < 0) | (early > six) | (six > n))
            or narita["table1"]["three_yes"] != [int(early.sum()), 0]
            or narita["table1"]["three_no"]
            != [int((six - early).sum()), int((n - six).sum())]
        ):
            raise ValueError("Chart incompatible with direct transitions")
        result[name] = {
            "three_no": (n - early).tolist(),
            "late_yes": (six - early).tolist(),
        }
    return result


def summarize(counts):
    japan, nih = counts["japan"], counts["nih"]
    return {
        "aggregate_counts": counts,
        "japan_to_nih": compare(japan, nih),
        "sensitivity": {
            "raw_rates": compare(japan, nih, pseudo=0),
            "halfway_to_pooled": compare(japan, nih, weight=0.5),
        },
        "narita_conditional": transitions(counts["narita"]),
    }


def render(summary):
    def rounded(obj):
        if isinstance(obj, dict):
            return {k: rounded(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [rounded(v) for v in obj]
        return round(float(obj), 10) if isinstance(obj, float) else obj

    return json.dumps(rounded(summary), indent=2, allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Source folder outside the repository")
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing articles"
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify the saved aggregates"
    )
    args = parser.parse_args()
    actual = render(summarize(sources.analyze(args.cache, args.fetch)))
    if args.check:
        if actual != (HERE / "results.json").read_text():
            raise SystemExit("Marrow results differ")
        print("Marrow sources and aggregate results agree.")
    else:
        print(actual, end="")


if __name__ == "__main__":
    main()
