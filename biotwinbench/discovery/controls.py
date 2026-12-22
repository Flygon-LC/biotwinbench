"""Finite, predeclared calibration draws. Never tune seeds by dropping a failed draw."""

from collections import defaultdict
from random import Random

from . import FORMS, PROTOCOL, catalog
from .rounds import digest, make_case
from .scoring import assess, summarize


def check(seed, draws, stress=False):
    if draws < 1:
        raise ValueError("Expected a positive draw count")
    rng = Random(seed)
    seen = set()
    results, problems = [], []
    for draw in range(draws):
        runs = defaultdict(list)
        for slot in catalog():
            for form in FORMS:
                case = make_case(slot, form, rng.getrandbits(128), stress)
                checksum = digest(case["public"])
                if checksum in seen:
                    problems.append([draw, slot["id"], form, "duplicate"])
                seen.add(checksum)
                for kind in ("baseline", "reference"):
                    entry = dict(answer=case["private"][kind], confidence=int(kind == "reference"))
                    row = assess(case, entry)
                    if row["status"] != "ok" or (
                        kind == "reference" and (not row["passed"] or row["quality"] < 0.99999)
                    ):
                        problems.append([draw, slot["id"], form, kind])
                    runs[kind].append(row)
        result = {k: summarize(rows) for k, rows in runs.items()}
        if (
            result["baseline"]["composite_100"] > 1e-8
            or result["baseline"]["passed"] > 0.05 * result["baseline"]["n"]
            or result["reference"]["composite_100"] < 99.99
        ):
            problems.append([draw, "control separation"])
        results.append(result)
    return dict(
        protocol=PROTOCOL,
        stress=stress,
        seed=seed,
        draws=results,
        unique_packets=len(seen),
        problems=problems,
        ok=not problems,
    )
