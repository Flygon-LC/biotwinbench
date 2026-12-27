"""Offline research diagnostic using only grouped counts. No participant rows."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

# Fixed before use on new counts. Within-trial contrasts from the two Newton samples.
GAP = (Fraction(21 * 30 - 7 * 49, 79) + Fraction(9 * 22 - 6 * 28, 50)) / (
    Fraction(49 * 30, 79) + Fraction(28 * 22, 50)
)


def score(data):
    """Calculate the observed relative reduction without disclosing events by marker in each group."""
    if not isinstance(data, dict) or set(data) != {"groups", "events_in_short"}:
        raise ValueError("provide only groups and events_in_short")
    k, rows = data["events_in_short"], data["groups"]
    if type(k) is not int or not isinstance(rows, list) or not rows:
        raise ValueError("expected integer total and nonempty list")
    bound_low = bound_high = 0
    base = cross = spread = Fraction(0)
    for row in rows:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or any(type(v) is not int for v in row)
        ):
            raise ValueError("expected [size, short, events] integers")
        n, s, e = row
        if n <= 0 or not (0 <= s <= n and 0 <= e <= n):
            raise ValueError("invalid group counts")
        bound_low += max(0, s + e - n)
        bound_high += min(s, e)
        base += Fraction(e * (n - e), n)
        cross += Fraction(s * e, n)
        spread += Fraction(s * (n - s), n)
    if not bound_low <= k <= bound_high:
        raise ValueError("overall short event count conflicts with group sizes")
    if not base or not spread:
        raise ValueError("no within-group event or marker contrast")
    diff = 2 * GAP * (k - cross) - GAP**2 * spread
    return {
        "pair_error_reduction_pct": float(100 * diff / base),
        "fixed_gap": float(GAP),
        "interpretation": "Observed matched differences only. No sampling interval or clinical estimate.",
    }


def example():
    root = Path(__file__).parent
    cases = json.loads((root / "results.json").read_text())["scans"]["cap"]["witness"]
    return {
        "groups": [[s + t, s, k + e] for table in cases for (s, k), (t, e) in table],
        "events_in_short": 58,
    }


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--example", action="store_true", help="print invented grouped counts"
    )
    g.add_argument("--input", type=Path, help="local grouped JSON")
    args = p.parse_args()
    try:
        print(
            json.dumps(
                example()
                if args.example
                else score(
                    json.loads(args.input.read_text(), object_pairs_hook=unique)
                ),
                indent=2,
            )
        )
    except (OSError, ValueError) as exc:
        p.error(str(exc))
