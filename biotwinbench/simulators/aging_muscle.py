"""Conditional muscle recovery over days with frozen whole-body feedback.

All observed inputs are percentages of that endpoint's pre-disuse baseline.
The fast states are readouts. They never change tissue sites or organ stocks.
"""

from functools import lru_cache
from math import exp, log
from statistics import fmean

from ..grader import _is_finite_number
from . import aging
from . import aging_longitudinal as chronic

# Rejc et al., Table 2 (quadriceps MRI, cm³) and digitized Fig. 2A
# (knee-extension MVC, N). Pre, end of bed rest, +14 days. Older arms
# have equal n. Pooling avoids assigning ambiguous symbol labels to arms.
DEVELOPMENT = (
    (23, (1988, 1867, 1954), (681, 614, 665)),
    (60, (1682.5, 1542.5, 1630.5), (545.5, 476, 548.5)),
)
ORGAN = "musculoskeletal"
METHODS = ("persistence", "return", "exponential", "frozen", "size_only", "fast")


@lru_cache(maxsize=96)
def _birthday(age):
    # Cache an immutable pre-disuse state only. _trace always copies it.
    return tuple(chronic._birthdays("combined", {age})[age])


def _reserve(state):
    t = chronic._tissue(state, ORGAN)
    inflammation = 0.62 * t.sasp + 0.38 * state[aging._SIGNAL]
    return t.stem_reserve * (1 - t.matrix_damage) / (1 + inflammation)


def _rate(records):
    """Pool dimensionless deficits first, allowing recovery beyond baseline."""
    post = sum(1 - p / b for b, p, _ in records)
    late = sum(1 - v / b for b, _, v in records)
    if not 0 < late < post:
        raise ValueError("Development data cannot determine a finite recovery rate")
    return -log(late / post) / 14


def _fast(s0, q0, time, ks, kq, gain):
    # Exact solution in tissue-adjusted days. The drive is proportional
    # to positive regrowth only. Calibrated ks and kq are distinct.
    es, eq = exp(-ks * time), exp(-kq * time)
    s = 1 + (s0 - 1) * es
    drive = max(0, 1 - s0) * ks * (es - eq) / (kq - ks)
    return s, 1 + (q0 - 1) * eq + gain * drive


def calibration():
    """Fit the pooled Rejc endpoints at 14 unscaled days."""
    ages, sizes, forces = zip(*DEVELOPMENT, strict=True)
    ks, kq = _rate(sizes), _rate(forces)
    residual = response = 0.0
    for (b, p, _), (base, post, end) in zip(sizes, forces, strict=True):
        s0 = p / b
        q0 = post / base / s0
        s, q = _fast(s0, q0, 14, ks, kq, 0)
        _, unit = _fast(s0, q0, 14, ks, kq, 1)
        residual += end / base - s * q
        response += s * (unit - q)
    return {
        "size_rate": ks,
        "strength_rate": kq,
        "gain": residual / response,
        "reference_reserve": fmean(_reserve(_birthday(age)) for age in ages),
    }


def _validate(case, subdivisions, coupled):
    if not isinstance(case, dict) or not case:
        raise ValueError("Expected a muscle recovery case")
    age = case.get("age")
    if type(age) is not int or not 20 <= age <= 114:
        raise ValueError("Expected integer starting age 20–114")
    for field in ("size0", "force0"):
        value = case.get(field)
        if not _is_finite_number(value) or not 1 <= value <= 200:
            raise ValueError(f"Expected {field} in [1, 200] percent of baseline")
    days = case.get("days")
    if (
        not isinstance(days, list)
        or not days
        or any(type(d) is not int or not 1 <= d <= 120 for d in days)
        or days != sorted(set(days))
    ):
        raise ValueError("Expected increasing unique integer follow-ups in days 1–120")
    if case.get("measure") not in ("volume", "area", "lean"):
        raise ValueError("Expected volume, area or lean")
    if case.get("mode") not in ("usual", "resistance", "aerobic"):
        raise ValueError("Expected usual, resistance or aerobic")
    if type(subdivisions) is not int or subdivisions not in (1, 2, 4):
        raise ValueError("Expected 1, 2 or 4 chronic steps per day")
    if type(coupled) is not bool:
        raise ValueError("Expected a boolean coupling flag")


def simulate(case, *, subdivisions=1, coupled=True):
    """Return every day through the last visit, including the recovery start.

    A positive size loss also initializes an injury in the matched chronic
    experiment. Switching off coupling removes the tissue clock adjustment
    while retaining the same chronic traces and initial measurements.
    """
    _validate(case, subdivisions, coupled)
    age = case["age"]
    days = range(case["days"][-1] + 1)
    s0, f0 = case["size0"] / 100, case["force0"] / 100
    # A near-zero site denominator amplifies roundoff in the matched gap.
    loss = 1 - s0 if 1 - s0 >= 1e-8 else 0.0
    start = _birthday(age)
    args = start, "combined", age, ORGAN, days
    peer = chronic._trace(*args, subdivisions=subdivisions)
    hit = chronic._trace(*args, loss=loss, subdivisions=subdivisions) if loss else peer
    gap = chronic._tissue(start, ORGAN).functional * loss
    fit = calibration()
    ks, kq = fit["size_rate"], fit["strength_rate"]
    clock = 0.0
    rows = []
    for day in days:
        t = chronic._tissue(hit[day], ORGAN)
        u = chronic._tissue(peer[day], ORGAN)
        speed = _reserve(hit[day]) / fit["reference_reserve"] if coupled else 1.0
        if day:
            clock += (rows[-1]["clock_rate"] + speed) / 2
        s, q = _fast(s0, f0 / s0, clock, ks, kq, fit["gain"])
        # With no measurable starting site loss there is no closure signal.
        remaining = (u.functional - t.functional) / gap if gap and day else 1.0
        rows.append(
            {
                "day": day,
                "size": 100 * s,
                "quality": 100 * q,
                "strength": 100 * s * q,
                "clock_days": clock,
                "clock_rate": speed,
                "remaining": remaining,
                "functional": t.functional,
                "peer_functional": u.functional,
                "flows": chronic._flows(start, hit[day], ORGAN),
                "peer_flows": chronic._flows(start, peer[day], ORGAN),
            }
        )
    return {
        "scope": "Conditional group recovery. The fast readouts and the site-loss mapping are hypotheses.",
        "age": age,
        "mode": case["mode"],
        "measure": case["measure"],
        "coupled": coupled,
        "subdivisions": subdivisions,
        "feedback": "combined",
        "site_loss_fraction": loss,
        "calibration": fit,
        "trajectory": rows,
    }


def controls(case):
    """Map method and requested day to (size, strength) in baseline points."""
    run = simulate(case)
    fit = run["calibration"]
    result = {method: {} for method in METHODS}
    s0, f0 = case["size0"], case["force0"]
    for day in case["days"]:
        row = run["trajectory"][day]
        remaining = row["remaining"]
        slow = 100 + (s0 - 100) * remaining, 100 + (f0 - 100) * remaining
        result["persistence"][day] = s0, f0
        result["return"][day] = 100, 100
        result["exponential"][day] = (
            100 + (s0 - 100) * exp(-fit["size_rate"] * day),
            100 + (f0 - 100) * exp(-fit["strength_rate"] * day),
        )
        result["frozen"][day] = slow
        result["size_only"][day] = row["size"], slow[1]
        result["fast"][day] = row["size"], row["strength"]
    return result
