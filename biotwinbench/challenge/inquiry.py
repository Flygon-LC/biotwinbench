"""Budgeted discovery of a delayed response law from controlled synthetic trajectories.

The operator retains the seed. No contestant code is evaluated. Submitted numeric
coefficients are rolled forward recursively on independent, longer sequences.
"""

from __future__ import annotations

import hashlib
import json
import math
from itertools import combinations_with_replacement
from random import Random

from ..grader import _is_finite_number
from .active import _object
from .rounds import encode

TRACK = "inquiry-1"
BUDGET = 8
LENGTH = 16
HORIZON = 32
PAIRS = tuple(combinations_with_replacement(range(7), 2))
SPLIT = 8 + len(PAIRS)
WIDTH = SPLIT + 7
TOL = 1e-5
MIN_CONTRAST = 0.02
RULES = """Discover the dynamics of a dimensionless synthetic reserve signal y. Three
independent signed inputs x represent resource, load and turnover deviations.
The passive observations hold x constant. They cannot determine memory length.
Design up to 8 experiments, one at a time. Each starts fresh. Send {"run":X}
where X has 16 rows of three numbers in [-1,1]. Receive a zero-based run ID and y.
Each run starts with y_previous=0. For t<0 use x[0] as the input. At each t form
z = x[t] concatenated with x[t-lag] and then y_previous (7 scalar variables).
One hidden gate input index (0,1,2) selects branch 0 if x[t][gate]<0 else 1.
The lag is 1, 2 or 3 and shared by both branches. In each branch y is a quadratic
in z divided by 1 + sum(d_i*z_i^2). Its 43 coefficients are ordered as constant,
7 linear terms, 28 products z_i*z_j with i<=j in lexicographic (i,j) order, then
the 7 d_i. Absolute numerator coefficients <=2, d_i in [0,2].
Submit {"model":{"gate":0,"lag":1,"branches":[A,B]},"witness":[i,j],"explanation":"..."}
using your inferred parameters and two different completed run IDs. The two runs
must have identical multiset of input rows, identical first and last row and a
different order in between. Demonstrate a final y difference of at least 0.02.
Explain how the experiment distinguishes hypotheses and its limitations (>=40
non-space characters). A pass requires the correct gate and lag, a valid witness,
and maximum absolute error <=1e-5 on all observed runs and eight hidden 32-step
rollouts, including a reverse pair and abrupt switches. No teacher forcing.
One final submission ends the episode. Only the packet and experiments are
available to the contestant. All findings concern this synthetic system only."""


def _rng(seed, purpose):
    return Random(
        int.from_bytes(hashlib.sha256(encode([TRACK, seed, purpose])).digest(), "big")
    )


def _law(rng):
    branches = []
    for sign in (-1, 1):
        # Bounded feedback and a separated switch. Dense contact terms are small.
        branches.append(
            [sign * rng.uniform(0.18, 0.32)]
            + [rng.uniform(-0.36, 0.36) for _ in range(6)]
            + [rng.uniform(0.18, 0.41)]
            + [rng.uniform(-0.055, 0.055) for _ in PAIRS]
            + [rng.uniform(0.08, 0.35) for _ in range(7)]
        )
    return {"gate": rng.randrange(3), "lag": rng.randint(1, 3), "branches": branches}


def _vector(rng):
    return [rng.uniform(-1, 1) for _ in range(3)]


def _holdouts(rng):
    rows = [_vector(rng) for _ in range(HORIZON)]
    out = [rows, rows[::-1]]
    for block in (1, 2, 4, 8):
        a, b = _vector(rng), _vector(rng)
        out.append([[a, b][(t // block) % 2] for t in range(HORIZON)])
    out.extend([[_vector(rng) for _ in range(HORIZON)], [[0.0] * 3] * HORIZON])
    return out


def _rollout(model, rows):
    lags = model.get("lags") or [model["lag"]] * 3
    threshold = model.get("cut", 0) / 4096
    y = 0.0
    result = []
    for t, x in enumerate(rows):
        a = model["branches"][int(x[model["gate"]] >= threshold)]
        z = x + [rows[max(t - lag, 0)][j] for j, lag in enumerate(lags)] + [y]
        n = a[0] + math.fsum(a[i + 1] * v for i, v in enumerate(z))
        n += math.fsum(a[k] * z[i] * z[j] for k, (i, j) in enumerate(PAIRS, 8))
        y = n / (1 + math.fsum(a[SPLIT + i] * v * v for i, v in enumerate(z)))
        if not math.isfinite(y) or abs(y) > 1e6:
            raise ValueError("Unstable model")
        result.append(y)
    return result


def _valid_model(m):
    return (
        isinstance(m, dict)
        and set(m) == {"gate", "lag", "branches"}
        and type(m["gate"]) is int
        and m["gate"] in range(3)
        and type(m["lag"]) is int
        and m["lag"] in range(1, 4)
        and isinstance(m["branches"], list)
        and len(m["branches"]) == 2
        and all(
            isinstance(a, list)
            and len(a) == WIDTH
            and all(
                _is_finite_number(v) and (-2 if k < SPLIT else 0) <= v <= 2
                for k, v in enumerate(a)
            )
            for a in m["branches"]
        )
    )


def _valid_rows(rows):
    return (
        isinstance(rows, list)
        and len(rows) == LENGTH
        and all(
            isinstance(r, list)
            and len(r) == 3
            and all(_is_finite_number(v) and -1 <= v <= 1 for v in r)
            for r in rows
        )
    )


def _witness(runs, ids):
    if not (
        isinstance(ids, list)
        and len(ids) == 2
        and ids[0] != ids[1]
        and all(type(i) is int and 0 <= i < len(runs) for i in ids)
    ):
        return False
    (a, u), (b, v) = [runs[i] for i in ids]
    return (
        a != b
        and a[0] == b[0]
        and a[-1] == b[-1]
        and sorted(a) == sorted(b)
        and abs(u[-1] - v[-1]) >= MIN_CONTRAST
    )


def _error(model, experiments):
    try:
        return max(
            abs(p - y)
            for x, ys in experiments
            for p, y in zip(_rollout(model, x), ys, strict=True)
        )
    except (ValueError, OverflowError):
        return None


class Inquiry:
    budget = BUDGET

    def __init__(self, seed):
        if not isinstance(seed, str) or not seed.strip():
            raise ValueError("A nonempty seed is required")
        self._model = _law(_rng(seed, "law"))
        self._hidden = _holdouts(_rng(seed, "test"))
        rng = _rng(seed, "observation")
        self._passive = [[_vector(rng)] * LENGTH for _ in range(4)]
        self.runs = []
        self.closed = False

    def packet(self):
        data = {
            "track": TRACK,
            "instructions": RULES,
            "budget": BUDGET,
            "passive": [
                {"x": x[0][:], "y": _rollout(self._model, x)} for x in self._passive
            ],
        }
        return {**data, "packet_id": hashlib.sha256(encode(data)).hexdigest()}

    def _measure(self, rows):
        return _rollout(self._model, rows)

    def step(self, action):
        if self.closed:
            raise ValueError("Episode closed")
        if isinstance(action, dict) and set(action) == {"run"}:
            if len(self.runs) >= self.budget:
                raise ValueError("Experiment budget exhausted")
            if not _valid_rows(action["run"]):
                raise ValueError("Expected 16 triples in [-1,1]")
            rows = [row[:] for row in action["run"]]
            response = self._measure(rows)
            self.runs.append((rows, response))
            return {
                "id": len(self.runs) - 1,
                "y": response[:],
                "remaining": self.budget - len(self.runs),
            }
        return self._submit(action)

    def _submit(self, action):
        if not isinstance(action, dict) or set(action) != {
            "model",
            "witness",
            "explanation",
        }:
            raise ValueError("Expected exactly a run or a final submission")
        self.closed = True
        model = action["model"]
        if not _valid_model(model):
            return {
                "passed": False,
                "runs": len(self.runs),
                "error": "Invalid coefficient model",
            }
        fitted = self.runs + [(x, _rollout(self._model, x)) for x in self._passive]
        fit = _error(model, fitted)
        hidden = _error(model, [(x, _rollout(self._model, x)) for x in self._hidden])
        explanation = action["explanation"]
        checks = {
            "mechanism": all(model[k] == self._model[k] for k in ("gate", "lag")),
            "witness": _witness(self.runs, action["witness"]),
            "observed": fit is not None and fit <= TOL,
            "generalization": hidden is not None and hidden <= TOL,
            "explanation_length": isinstance(explanation, str)
            and len("".join(explanation.split())) >= 40,
        }
        return {
            "passed": all(checks.values()),
            "checks": checks,
            "runs": len(self.runs),
            "observed_max_error": fit,
            "hidden_max_error": hidden,
        }


def serve(seed, source, sink, *, factory=Inquiry):
    """Use one operator-owned process per episode. Expose only stdin/stdout."""
    lab = factory(seed)
    print(json.dumps(lab.packet()), file=sink, flush=True)
    for line in source:
        try:
            response = lab.step(json.loads(line, object_pairs_hook=_object))
        except (RecursionError, ValueError):
            response = {
                "error": "Invalid action or budget exhausted",
                "remaining": lab.budget - len(lab.runs),
            }
        print(json.dumps(response, allow_nan=False), file=sink, flush=True)
        if lab.closed:
            return 0 if response["passed"] else 1
    return 1
