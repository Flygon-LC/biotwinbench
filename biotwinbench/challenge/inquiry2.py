"""Sequential threshold identification and prospective falsification, inquiry-2."""

import hashlib
from random import Random

from ..grader import _is_finite_number
from .inquiry import (
    LENGTH,
    MIN_CONTRAST,
    TOL,
    Inquiry,
    _error,
    _holdouts,
    _law,
    _rollout,
    _valid_model,
    _valid_rows,
    _vector,
)
from .rounds import encode

TRACK = "inquiry-2"
BUDGET = 9
LIMIT = 2047
PILOT_RULES = """Discover the dynamics of a dimensionless synthetic signal y. Three
signed inputs x represent resource, load and turnover deviations. Observations
are noiseless up to floating-point precision. Each passive record holds x
constant for 16 steps. Delays are invisible under this design.

Choose up to 9 experiments sequentially. Send {"run":X} with X a 16 by 3 array
of numbers in [-1,1]. Receive {"id":i,"y":[16 outputs],"remaining":n}, IDs from 0.
Every passive, active and test trace starts fresh at t=0 with previous output 0.
All indices start at 0. At t, z consists of the three current inputs x[t], then
three delayed values x[max(0,t-lags[j])][j] for j=0,1,2, then the previous output
(y[t-1] when t>0). Each lag independently belongs to {1,2,3}.
A hidden gate index in {0,1,2} and integer cut in [-2047,2047] select branch
0 when x[t][gate] < cut/4096, else branch 1. Each branch has 43 coefficients:
a constant c, 7 linear b_i, 28 quadratic q_ij for i<=j in lexicographic (i,j)
order and 7 denominator weights d_i. The exact recurrence is
y[t] = (c + sum(b_i*z_i) + sum(q_ij*z_i*z_j)) / (1 + sum(d_i*z_i*z_i)).
Numerator coefficients in [-2,2], d_i in [0,2]. Each product appears once.

Commit to a model AND three new tests before seeing their results. Send exactly
{"model":{"gate":g,"lags":[l0,l1,l2],"cut":k,"branches":[u,v]},
 "tests":[A,B,C],"forecast":[fA,fB,fC]} where each test is a fresh 16 by 3
array, distinct from every observed trace, and forecasts are final outputs.
A and B must have the same first and last rows and the same multiset of rows,
in a different order. A[-1][g] must equal (k-1)/4096. C must be identical to A
except C[-1][g] = k/4096. Input equality is exact. The absolute final differences
A vs B and A vs C must each be >=0.02. For EVERY rival changing only one lag
to another allowed value, or cut by +1 or -1 within bounds, at least one of
the three final values must differ from that rival's prediction by >=0.02.
All rivals keep the other true parameters fixed. Use the experiments to bracket
the cut: the observed inputs must also separate it from each allowed adjacent
cut by at least one branch assignment. No explanation text is graded.

One final submission ends the episode. Pass requires all conditions above,
the true gate, cut and lags, absolute forecast errors <=1e-5, and max absolute
error <=1e-5 on every observed and proposed trace and eight hidden 32-step
traces including a reverse pair and abrupt switches, recursively without teacher
forcing. Use only this packet and your own experiments. Synthetic system only."""


RULES = PILOT_RULES + """

Each branch u or v is a flat JSON array of exactly 43 numbers, in order
[c,b_0,...,b_6,q_00,q_01,...,q_66,d_0,...,d_6]. The bracket uses only passive
observations and your completed experiments. A, B and C cannot supply it.
The observed error check includes the three proposed tests along with the
passive and completed traces. The generalization check uses the hidden set."""


def _rng(seed, purpose):
    return Random(
        int.from_bytes(hashlib.sha256(encode([TRACK, seed, purpose])).digest(), "big")
    )


def _valid_mechanism(m):
    if not isinstance(m, dict) or set(m) != {"gate", "lags", "cut", "branches"}:
        return False
    return (
        type(m["cut"]) is int
        and abs(m["cut"]) <= LIMIT
        and isinstance(m["lags"], list)
        and len(m["lags"]) == 3
        and all(type(v) is int and 1 <= v <= 3 for v in m["lags"])
        and _valid_model({"gate": m["gate"], "lag": 1, "branches": m["branches"]})
    )


def _rivals(model):
    for j, lag in enumerate(model["lags"]):
        for alternative in (1, 2, 3):
            if alternative != lag:
                lags = model["lags"][:]
                lags[j] = alternative
                yield {**model, "lags": lags}
    for cut in (model["cut"] - 1, model["cut"] + 1):
        if abs(cut) <= LIMIT:
            yield {**model, "cut": cut}


def _bracketed(model, observed):
    values = [x[model["gate"]] for rows, _ in observed for x in rows]
    cut = model["cut"]
    return all(
        any(k - 1 <= 4096 * x < k for x in values)
        for k in (cut, cut + 1)
        if -LIMIT < k <= LIMIT
    )


def _design(model, tests, observed):
    a, b, c = tests
    expected = a[-1][:]
    expected[model["gate"]] = model["cut"] / 4096
    return (
        a != b
        and a[0] == b[0]
        and a[-1] == b[-1]
        and sorted(a) == sorted(b)
        and a[-1][model["gate"]] == (model["cut"] - 1) / 4096
        and c == [*a[:-1], expected]
        and all(test != rows for test in tests for rows, _ in observed)
    )


class Inquiry2(Inquiry):
    budget = BUDGET

    def __init__(self, seed):
        if not isinstance(seed, str) or not seed.strip():
            raise ValueError("A nonempty seed is required")
        rng = _rng(seed, "law")
        base = _law(rng)
        self._model = {
            "gate": base["gate"],
            "branches": base["branches"],
            "lags": [rng.randint(1, 3) for _ in range(3)],
            "cut": rng.randint(-LIMIT, LIMIT),
        }
        self._hidden = _holdouts(_rng(seed, "test"))
        rng = _rng(seed, "observation")
        self._passive = [[_vector(rng)] * LENGTH for _ in range(4)]
        self.runs = []
        self.closed = False

    def packet(self, *, pilot=False):
        data = {
            "track": TRACK,
            "instructions": PILOT_RULES if pilot else RULES,
            "budget": self.budget,
            "passive": [
                {"x": x[0][:], "y": _rollout(self._model, x)} for x in self._passive
            ],
        }
        return {**data, "packet_id": hashlib.sha256(encode(data)).hexdigest()}

    def _submit(self, action):
        if not isinstance(action, dict) or set(action) != {
            "model",
            "tests",
            "forecast",
        }:
            raise ValueError("Expected exactly a run or a final submission")
        self.closed = True
        model, tests, forecast = (action[k] for k in ("model", "tests", "forecast"))
        if not (
            _valid_mechanism(model)
            and isinstance(tests, list)
            and len(tests) == 3
            and all(_valid_rows(rows) for rows in tests)
            and isinstance(forecast, list)
            and len(forecast) == 3
            and all(_is_finite_number(v) for v in forecast)
        ):
            return {
                "passed": False,
                "runs": len(self.runs),
                "error": "Invalid model, tests or forecasts",
            }
        observed = self.runs + [(x, _rollout(self._model, x)) for x in self._passive]
        challenge = [(x, _rollout(self._model, x)) for x in tests]
        finals = [y[-1] for _, y in challenge]
        separation = min(
            max(abs(_rollout(rival, x)[-1] - y[-1]) for x, y in challenge)
            for rival in _rivals(self._model)
        )
        fit = _error(model, observed + challenge)
        hidden = _error(model, [(x, _rollout(self._model, x)) for x in self._hidden])
        checks = {
            "mechanism": all(
                model[k] == self._model[k] for k in ("gate", "lags", "cut")
            ),
            "bracket": _bracketed(self._model, observed),
            "design": _design(self._model, tests, observed),
            "contrasts": all(abs(finals[0] - y) >= MIN_CONTRAST for y in finals[1:]),
            "falsification": separation >= MIN_CONTRAST,
            "forecast": all(
                abs(p - y) <= TOL for p, y in zip(forecast, finals, strict=True)
            ),
            "observed": fit is not None and fit <= TOL,
            "generalization": hidden is not None and hidden <= TOL,
        }
        return {
            "passed": all(checks.values()),
            "checks": checks,
            "runs": len(self.runs),
            "observed_max_error": fit,
            "hidden_max_error": hidden,
            "min_separation": separation,
        }
