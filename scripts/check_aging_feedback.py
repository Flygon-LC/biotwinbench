"""Supplementary matched injuries and retrospective staining checks.

Run python -m scripts.check_aging_feedback from the repository root.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from statistics import fmean

from biotwinbench.simulators import aging, aging_markers


def _pair(control, hit, system, age):
    start = age - 20
    a, b = control["trajectory"], hit["trajectory"]
    if a[:start] != b[:start]:
        raise ValueError("The injury changed the pre-event trajectory")

    def gap(index, field):
        return a[index]["tissues"][system][field] - b[index]["tissues"][system][field]

    return {
        "recovery_pct": 100
        * (1 - gap(start + 5, "functional") / gap(start, "functional")),
        "excess_persistent_pp": -100 * gap(start + 5, "persistent"),
        "reserve_gap": gap(start + 5, "reserve"),
    }


def _check(mode):
    baseline = aging.simulate(feedback=mode)
    peak = baseline["peak_conservation_error"]
    markers = aging_markers.compare(baseline)["markers"]
    result = {
        "staining_concordance": {
            name: {k: v["concordance"] for k, v in marker["scores"].items()}
            for name, marker in markers.items()
        },
        "injuries": {},
    }
    for age in (30, 80):
        rows = {}
        for system in aging.PROFILES:
            hit = aging.simulate(
                feedback=mode,
                injury_organ=system,
                injury_age=age,
                injury_fraction=0.15,
                end_age=age + 5,
            )
            peak = max(peak, hit["peak_conservation_error"])
            rows[system] = _pair(baseline, hit, system, age)
        result["injuries"][str(age)] = {
            "systems": rows,
            "mean": {
                key: fmean(row[key] for row in rows.values())
                for key in next(iter(rows.values()))
            },
        }
    result["peak_site_error"] = peak
    return result


def _developmental_pair(draw):
    """Hold the site, injury, age and developmental draw fixed across all modes."""
    seed, arm = draw
    outcomes = {}
    for mode in aging.FEEDBACK_MODES:
        params = {"seed": seed, "arm": arm, "feedback": mode, "end_age": 85}
        peer = aging.simulate(**params)
        hit = aging.simulate(
            **params, injury_organ="renal", injury_age=80, injury_fraction=0.15
        )
        outcomes[mode] = _pair(peer, hit, "renal", 80)
    return {"seed": seed, "arm": arm, "outcomes": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as pool:
        modes = dict(
            zip(
                aging.FEEDBACK_MODES,
                pool.map(_check, aging.FEEDBACK_MODES),
                strict=True,
            )
        )
        draws = [(seed, arm) for seed in range(5) for arm in ("original", "reciprocal")]
        sensitivity = list(pool.map(_developmental_pair, draws))
    print(
        json.dumps(
            {
                "scope": "Exploratory. Mean across ten separate simulated injuries per age, each matched to its own mode. Marker ordering reuses Idda et al. (2020).",
                "seed": 42,
                "arm": "original",
                "steps_per_year": 12,
                "injury_fraction": 0.15,
                "years_after_injury": 5,
                "modes": modes,
                "developmental_sensitivity": {
                    "organ": "renal",
                    "injury_age": 80,
                    "draws": sensitivity,
                },
            },
            indent=2,
            allow_nan=False,
        )
    )
