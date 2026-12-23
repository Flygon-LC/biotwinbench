"""Assimilate two visits into the physical readouts of the coupled aging model.

The synthetic path supplies a drift for residual strength per kg of lean
mass and for lean mass. Subtotal fat has its own state. No visceral-to-DXA
conversion is assumed. All learned adjustments come from development visits.
"""

import math
from functools import lru_cache
from statistics import fmean, pstdev

from ..challenge.transfer_engine import solve
from . import aging

CHANNELS = ("grip", "lean", "fat")
Visit = tuple[float, float, float]


def _valid(x):
    return type(x) in (int, float) and math.isfinite(x)


def _state(visit: Visit) -> Visit:
    if len(visit) != 3 or not all(_valid(v) and 0 < v <= 1000 for v in visit):
        raise ValueError("Expected three positive measurements in kg (maximum 1000)")
    g, m, f = map(math.log, visit)
    return g - m, m, f


@lru_cache(maxsize=1)
def _path():
    """Only population readouts are cached, never a participant's observations."""
    simulation = aging.simulate(
        feedback="combined", seed=42, arm="original", steps_per_year=12, end_age=115
    )
    path = {}
    for step in simulation["trajectory"]:
        muscle = step["organs"]["musculoskeletal"]
        path[step["age"]] = _state(
            (muscle["grip_strength_kg"], muscle["lean_mass_kg"], 1.0)
        )
    return path


def _at(age):
    path = _path()
    year = math.floor(age)
    return tuple(
        x + (age - year) * (y - x)
        for x, y in zip(path[year], path[math.ceil(age)], strict=True)
    )


def _difference(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _inputs(age, sex, first, second, physiology):
    if not _valid(age) or not 20 <= age <= 107 or not _valid(sex) or sex not in (1, 2):
        raise ValueError("Expected first age 20–107 and workbook sex code 1 or 2")
    before, now = _state(first), _state(second)
    if physiology:
        a, b, c = (_at(age + offset) for offset in (0, 4, 8))
        past, future = _difference(b, a), _difference(c, b)
    else:
        past = future = (0.0,) * 3
    innovation = _difference(_difference(now, before), past)
    return (age, sex, *now, *innovation), now, future


def regression(xs, ys, penalties):
    """Ridge in standardized predictor units with a free intercept."""
    columns = list(zip(*xs, strict=True))
    if len(xs) < 2 or len(columns) != len(penalties):
        raise ValueError("Invalid calibration design")
    mean = list(map(fmean, columns))
    scale = [pstdev(c) or 1.0 for c in columns]
    z = [[(v - m) / s for v in c] for c, m, s in zip(columns, mean, scale, strict=True)]

    def product(a, b):
        return fmean(x * y for x, y in zip(a, b, strict=True))

    a = [
        [product(c, d) + (penalties[i] if i == j else 0.0) for j, d in enumerate(z)]
        for i, c in enumerate(z)
    ]
    coef = solve(a, [product(c, ys) for c in z])
    return {"mean": mean, "scale": scale, "intercept": fmean(ys), "coef": coef}


def apply(fit, inputs):
    return fit["intercept"] + math.fsum(
        b * (x - m) / s
        for b, x, m, s in zip(
            fit["coef"], inputs, fit["mean"], fit["scale"], strict=True
        )
    )


def calibrate(records, *, physiology=True):
    """Estimate one correction to each state transition. Use training records only."""
    rows = []
    for age, sex, first, second, target in records:
        x, now, drift = _inputs(age, sex, first, second, physiology)
        rows.append((x, _difference(_difference(_state(target), now), drift)))
    xs = [x for x, _ in rows]
    rules = []
    for j in range(3):
        # Shared demographic effects. Regularize cross-state effects more strongly.
        penalties = [0.15, 0.15] + [0.1 if i % 3 == j else 1.0 for i in range(6)]
        rules.append(regression(xs, [y[j] for _, y in rows], penalties))
    return {"physiology": physiology, "rules": rules}


def forecast(model, age: float, sex: int, first: Visit, second: Visit, steps: int = 1):
    """Advance the state recursively without using future observations.

    Steps are nominal study waves. Only the first step is calibrated here.
    """
    if type(steps) is not int or not 1 <= steps <= 20:
        raise ValueError("Expected 1–20 visits")
    output = []
    for _ in range(steps):
        x, now, drift = _inputs(age, sex, first, second, model["physiology"])
        adjustments = [apply(rule, x) for rule in model["rules"]]
        quality, lean, fat = (
            start + change + adjustment
            for start, change, adjustment in zip(now, drift, adjustments, strict=True)
        )
        next_visit = tuple(map(math.exp, (quality + lean, lean, fat)))
        _state(next_visit)
        output.append(next_visit)
        first, second = second, next_visit
        age += 4
    return output
