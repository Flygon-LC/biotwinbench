"""Noisy experiments with a hidden relay, lag filters and feedback."""

import hashlib
from math import fsum, sqrt
from random import Random

from ..grader import _is_finite_number
from .inquiry import LENGTH, Inquiry, _holdouts, _valid_rows, _vector
from .rounds import encode

TRACK = "inquiry-3"
BUDGET = 12
LIMIT = 2047
GRID = 4096
RMSE = 0.012
PEAK = 0.055
SEPARATION = 0.025
DISCRETE = ("gate", "dwell", "on", "off", "lags", "modes", "shift")
RULES = """Identify a hidden dynamic system from noisy scalar sensor readings.
Everything is dimensionless and synthetic. Use only this packet and experiments.
A passive trace repeats its single x for 16 steps. Send {"run":X} for each
experiment. X has 16 rows of three numbers in [-1,1]. Receive {"id":i,"y":Y,
"remaining":n}. IDs start at 0, Y contains 16 noisy outputs, budget 12 runs.
All traces reset independently, including passive, proposed and hidden trials.

At t=0 the relay starts OFF and the previous residual u[-1]=0. At each step
FIRST update the relay. Set it ON if the last dwell consecutive values of
x[t][gate], including the current one, were all >= on/4096. Set it OFF if they
were all <= -off/4096. Otherwise keep its state. Count only rows in this trace
for switching, so no switch before t=dwell-1. gate is 0,1,2; dwell is 1 or 2;
on and off are independent positive integers from 1 to 2047 inclusive.

For each input j=0,1,2 there is an unknown lag L=lags[j] in {1,2,3} and filter
m=modes[j] in {0,1,2}. Let a=x[max(0,t-L)][j], b=x[max(0,t-L-1)][j].
h[j] is a for m=0, (a+b)/2 for m=1, (a-b)/2 for m=2.
shift s is 0,1 or 2. The hidden residual u[t] is the dot product of the
current branch's 11 coefficients with this feature vector in this order:
[1,u[t-1],x0,x1,x2,h0,h1,h2,x0*h[s],x1*h[(s+1)%3],x2*h[(s+2)%3]]
where xj denotes x[t][j]. Feedback uses the previous CLEAN residual even
when switching. The clean output is u[t] plus 1.25 if ON or minus 1.25 if OFF.
True coefficients: abs(bias)<=.03, feedback .14 to .24, absolute values of
the three x terms .03 to .07, h terms .075 to .11, products .035 to .065.
All measurements add independent uniform noise in [-.003,.003] and exactly one
uniformly chosen step per trace has an additional random +.09 or -.09 spike.
The sensor never changes the dynamics. Sign always indicates the relay state.

Submit exactly one final JSON object, with placeholders filled in:
{"model":{"gate":g,"dwell":d,"on":p,"off":q,"lags":[l0,l1,l2],
"modes":[m0,m1,m2],"shift":s,"branches":[U,V]},"tests":[A,B,C,D],
"forecast":[YA,YB,YC,YD]}. U and V are flat arrays of 11 numbers in [-.5,.5]
for OFF and ON respectively. Each test is a new 16 by 3 experiment, distinct
from all other tests and all observed traces. Each forecast gives all 16 clean
outputs for the corresponding test. Do not query these tests before submitting.

A,B must be exactly identical except for the final gate input, p/4096 in A
and (p-1)/4096 in B. A must finish ON and B OFF. C,D must be identical except
for the final gate input, -q/4096 in C and -(q-1)/4096 in D. C must finish OFF
and D ON. For EVERY alternative changing only one lag, one mode or the shift
to any other allowed value with all other true parameters unchanged, some clean
output in the four proposed tests must change by >=.025 in absolute value.
Separately, your completed active runs alone must distinguish every legal
adjacent threshold (on or off changed by one) by a different relay state on
at least one step for each rival. Proposed tests cannot supply that evidence.

Pass requires the exact seven discrete fields, evidence and test design above,
and accurate predictions. Both your forecasts and submitted model are checked
against clean trajectories. Model rollouts use their own previous residuals.
Each of these sets must have pooled RMSE <=.012 and max absolute error <=.055:
forecasts for A-D; model on all passive and active runs; model on A-D; model
on eight hidden 32-step runs including abrupt switching, reversals and zero.
No coefficient equality test. A final submission ends the episode."""


HARD_TRACK = "inquiry-4"
HARD_RULES = (
    RULES.replace("budget 12 runs", "budget 8 runs")
    .replace("[-.003,.003]", "[-.006,.006]")
    .replace(
        "random +.09 or -.09 spike.",
        "spike with random sign and uniform magnitude in [.025,.08].",
    )
    + """

The four passive traces all have x=[0,0,0]. They reveal no switch.
Send the final object directly, without a wrapper. Neighboring thresholds
outside 1..2047 are excluded. Two traces are distinct if any input differs.
An invalid run or unrecognized object returns an error and spends no run.
A recognized final object closes the session even if its contents are invalid."""
)


def _rng(seed, purpose, track=TRACK):
    return Random(
        int.from_bytes(hashlib.sha256(encode([track, seed, purpose])).digest(), "big")
    )


def _law(rng):
    def signed(lo, hi):
        return rng.choice((-1, 1)) * rng.uniform(lo, hi)

    return {
        "gate": rng.randrange(3),
        "dwell": rng.randint(1, 2),
        "on": rng.randint(1, LIMIT),
        "off": rng.randint(1, LIMIT),
        "lags": [rng.randint(1, 3) for _ in range(3)],
        "modes": [rng.randrange(3) for _ in range(3)],
        "shift": rng.randrange(3),
        "branches": [
            [rng.uniform(-0.03, 0.03), rng.uniform(0.14, 0.24)]
            + [signed(0.03, 0.07) for _ in range(3)]
            + [signed(0.075, 0.11) for _ in range(3)]
            + [signed(0.035, 0.065) for _ in range(3)]
            for _ in range(2)
        ],
    }


def _states(model, rows):
    active = False
    high = low = 0
    for x in rows:
        value = GRID * x[model["gate"]]
        high = high + 1 if value >= model["on"] else 0
        low = low + 1 if value <= -model["off"] else 0
        if high >= model["dwell"]:
            active = True
        elif low >= model["dwell"]:
            active = False
        yield active


def _clean(model, rows):
    u = 0.0
    out = []
    for t, (x, active) in enumerate(zip(rows, _states(model, rows), strict=True)):
        h = []
        for j, lag in enumerate(model["lags"]):
            a = rows[max(0, t - lag)][j]
            b = rows[max(0, t - lag - 1)][j]
            h.append((a, (a + b) / 2, (a - b) / 2)[model["modes"][j]])
        z = [1.0, u, *x, *h, *(x[j] * h[(j + model["shift"]) % 3] for j in range(3))]
        u = fsum(a * b for a, b in zip(model["branches"][active], z, strict=True))
        out.append(u + (1.25 if active else -1.25))
    return out


def _observe(model, rows, rng):
    spike = rng.randrange(LENGTH)
    return [
        v
        + rng.uniform(-0.003, 0.003)
        + (rng.choice((-0.09, 0.09)) if t == spike else 0.0)
        for t, v in enumerate(_clean(model, rows))
    ]


def _numbers(values, length, bound):
    return (
        isinstance(values, list)
        and len(values) == length
        and all(_is_finite_number(v) and abs(v) <= bound for v in values)
    )


def _valid(model):
    def index(v, lo, hi):
        return type(v) is int and lo <= v <= hi

    return (
        isinstance(model, dict)
        and set(model) == {*DISCRETE, "branches"}
        and index(model["gate"], 0, 2)
        and index(model["shift"], 0, 2)
        and index(model["dwell"], 1, 2)
        and index(model["on"], 1, LIMIT)
        and index(model["off"], 1, LIMIT)
        and all(
            isinstance(model[k], list)
            and len(model[k]) == 3
            and all(index(v, lo, lo + 2) for v in model[k])
            for k, lo in (("lags", 1), ("modes", 0))
        )
        and isinstance(model["branches"], list)
        and len(model["branches"]) == 2
        and all(_numbers(v, 11, 0.5) for v in model["branches"])
    )


def _rivals(model):
    for k, first in (("lags", 1), ("modes", 0)):
        for j, original in enumerate(model[k]):
            for alt in range(first, first + 3):
                if alt != original:
                    changed = model[k][:]
                    changed[j] = alt
                    yield {**model, k: changed}
    for s in range(3):
        if s != model["shift"]:
            yield {**model, "shift": s}


def _bracketed(model, runs):
    for key in ("on", "off"):
        for delta in (-1, 1):
            trial = model[key] + delta
            if 1 <= trial <= LIMIT:
                rival = {**model, key: trial}
                if not any(
                    list(_states(rival, x)) != list(_states(model, x)) for x, _ in runs
                ):
                    return False
    return True


def _design(model, tests, observed):
    gate = model["gate"]
    if any(x in observed or x in tests[:i] for i, x in enumerate(tests)):
        return False
    for (a, b), cut, sign in (
        (tests[:2], model["on"], 1),
        (tests[2:], model["off"], -1),
    ):
        last = a[-1][:]
        last[gate] = sign * (cut - 1) / GRID
        if (
            a[-1][gate] != sign * cut / GRID
            or b != [*a[:-1], last]
            or list(_states(model, a))[-1] != (sign > 0)
            or list(_states(model, b))[-1] != (sign < 0)
        ):
            return False
    return True


def _metrics(predicted, actual):
    errors = [
        abs(p - y)
        for pp, yy in zip(predicted, actual, strict=True)
        for p, y in zip(pp, yy, strict=True)
    ]
    peak = max(errors)
    # Avoid overflow with arbitrarily large but finite submitted forecasts.
    rmse = (
        peak * sqrt(fsum((e / peak) ** 2 for e in errors) / len(errors))
        if peak
        else 0.0
    )
    return {"rmse": rmse, "max": peak}


class Inquiry3(Inquiry):
    budget = BUDGET
    track = TRACK
    rules = RULES

    @staticmethod
    def _passive_input(rng):
        return _vector(rng)

    def _record(self, rows, rng):
        return _observe(self._model, rows, rng)

    def __init__(self, seed):
        if not isinstance(seed, str) or not seed.strip():
            raise ValueError("A nonempty seed is required")
        self._model = _law(_rng(seed, "law", self.track))
        self._hidden = _holdouts(_rng(seed, "holdout", self.track))
        rng = _rng(seed, "passive", self.track)
        self._passive = [[self._passive_input(rng)] * LENGTH for _ in range(4)]
        self._packet_data = {
            "track": self.track,
            "instructions": self.rules,
            "budget": self.budget,
            "passive": [{"x": x[0], "y": self._record(x, rng)} for x in self._passive],
        }
        self._noise = _rng(seed, "sensor", self.track)
        self.runs = []
        self.closed = False

    def packet(self):
        from copy import deepcopy

        data = deepcopy(self._packet_data)
        return {**data, "packet_id": hashlib.sha256(encode(data)).hexdigest()}

    def _measure(self, rows):
        return self._record(rows, self._noise)

    def _submit(self, action):
        if not isinstance(action, dict) or set(action) != {
            "model",
            "forecast",
            "tests",
        }:
            raise ValueError("Expected exactly a run or a final submission")
        self.closed = True
        m, tests, forecast = (action[k] for k in ("model", "tests", "forecast"))
        if not (
            _valid(m)
            and isinstance(tests, list)
            and len(tests) == 4
            and all(_valid_rows(x) for x in tests)
            and isinstance(forecast, list)
            and len(forecast) == 4
            and all(_numbers(f, LENGTH, 1e308) for f in forecast)
        ):
            return {
                "passed": False,
                "runs": len(self.runs),
                "error": "Invalid model, tests or forecasts",
            }
        observed = self._passive + [x for x, _ in self.runs]
        truth = [_clean(self._model, x) for x in tests]
        separation = min(
            max(
                abs(r - y)
                for x, yy in zip(tests, truth, strict=True)
                for r, y in zip(_clean(rival, x), yy, strict=True)
            )
            for rival in _rivals(self._model)
        )
        checks = {
            "mechanism": all(m[k] == self._model[k] for k in DISCRETE),
            "bracket": _bracketed(self._model, self.runs),
            "design": _design(self._model, tests, observed),
            "falsification": separation >= SEPARATION,
        }
        errors = {"forecast": _metrics(forecast, truth)}
        for name, inputs in (
            ("observed", observed),
            ("prospective", tests),
            ("generalization", self._hidden),
        ):
            errors[name] = _metrics(
                [_clean(m, x) for x in inputs], [_clean(self._model, x) for x in inputs]
            )
        for name, metric in errors.items():
            checks[name] = metric["rmse"] <= RMSE and metric["max"] <= PEAK
        return {
            "passed": all(checks.values()),
            "checks": checks,
            "runs": len(self.runs),
            "errors": errors,
            "min_separation": separation,
        }


class Inquiry4(Inquiry3):
    """Restricted design with no passive switch clues and variable outliers."""

    budget = 8
    track = HARD_TRACK
    rules = HARD_RULES

    @staticmethod
    def _passive_input(rng):
        return [0.0, 0.0, 0.0]

    def _record(self, rows, rng):
        spike = rng.randrange(LENGTH)
        amplitude = rng.choice((-1, 1)) * rng.uniform(0.025, 0.08)
        return [
            y + rng.uniform(-0.006, 0.006) + (amplitude if i == spike else 0.0)
            for i, y in enumerate(_clean(self._model, rows))
        ]
