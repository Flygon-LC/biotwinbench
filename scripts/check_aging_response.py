"""Exploratory check of what remains visible after masking the year-one states."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import median

from biotwinbench.challenge.aging_recovery import MEASURES, _case
from biotwinbench.simulators import aging


def _probe(case):
    # Reuse the public observation rule, including subtraction before rounding.
    # No pilot seeds, labels, submissions or ranking enter these new examples.
    age, organ, field = case
    settings = {} if field == "reference" else {field: 0.4}
    params = {
        "feedback": "combined",
        "seed": 42,
        "arm": "original",
        "steps_per_year": 6,
        "change_age": age,
        "injury_age": age,
        "injury_fraction": 0.15,
        "end_age": age + 5,
        "mechanisms": aging.Mechanisms(**settings),
    }
    _, row, answer = _case(("probe", "contrast", field, organ, params))
    return row["delta1"], answer


def _summarize(pairs):
    visible, recovery, persistent = [], [], []
    for (before, ref), (after, alt) in pairs:
        visible.append(sum(before[k] != after[k] for k in MEASURES))
        recovery.append(abs(alt["recovery_pct"] - ref["recovery_pct"]))
        persistent.append(abs(alt["excess_persistent_pp"] - ref["excess_persistent_pp"]))
    return {
        "pairs": len(visible),
        "identical_year_one_responses": visible.count(0),
        "measurements": len(visible) * len(MEASURES),
        "changed_measurements": sum(visible),
        "median_absolute_recovery_change_pp": median(recovery),
        "median_absolute_persistent_change_pp": median(persistent),
    }


def check(workers):
    arms = ("reference", "autophagy", "clearance")
    cases = list(product((50, 80), aging.PROFILES, arms))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(cases, pool.map(_probe, cases), strict=True))
    return {
        field: _summarize(
            (results[age, organ, "reference"], results[age, organ, field])
            for age, organ, condition in cases
            if condition == field
        )
        for field in arms[1:]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    print(json.dumps(check(parser.parse_args().workers), indent=2, allow_nan=False))
