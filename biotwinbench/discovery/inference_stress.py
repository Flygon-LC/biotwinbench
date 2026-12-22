"""Optional second protocol for dynamic mixture inference and nested symbolic laws."""

from __future__ import annotations

import json
import math
import random
import statistics
from itertools import permutations

from .inference import _number, _unique_fields
from .inference_theory import _ridge

SUITES = {"theory": "TheoryBench", "blackbox": "BlackBoxBioBench"}
_OPS = {"wave": math.sin, "saturation": math.tanh, "bend": lambda z: z * abs(z)}
_GAINS = (-1.25, -0.5, 0.5, 1.25)


def make(suite, index, seed):
    if suite not in SUITES or type(seed) is not int or type(index) is not int or not 0 <= index < 30:
        raise ValueError("Invalid stress case")
    rng = random.Random(f"stress1/{suite}/{index}/{seed}")
    return (_box if suite == "blackbox" else _theory)(rng, *divmod(index, 10))


def _bernstein(x, count):
    d = count - 1
    return [math.comb(d, k) * (1 - x) ** (d - k) * x**k for k in range(count)]


def _project(mix, state, controls):
    return sum(
        b * sum(w * u for w, u in zip(row, controls)) for b, row in zip(_bernstein(state, len(mix)), mix)
    )


def _curve(world, z):
    return sum(a * z**i for i, a in enumerate(world["curve"]))


def _advance(p, last, command):
    return p["memory"] * last + (1 - p["memory"]) * command


def _forecasts(p, mix, response):
    estimates = []
    for episode in p["sequences"]:
        state = p["initial"]
        for command, controls in episode:
            state = _advance(p, state, command)
            estimates.append(response(_project(mix, state, controls)))
    return estimates


def _box(rng, level, family):
    width, count = 8 + 4 * level + family % 3, 3 + level
    mix = []
    for _ in range(count):
        active = rng.sample(range(width), count + family % 2)
        row = [rng.uniform(0.1, 1.3) if i in active else 0 for i in range(width)]
        mix.append([x / sum(row) for x in row])
    g = {
        "curve": [
            rng.uniform(-1, 1),
            rng.uniform(0.8, 2),
            rng.uniform(-0.3, 0.3),
            rng.uniform(-0.2, 0.2),
            rng.uniform(-0.15, 0.15),
        ],
        "mix": mix,
    }
    public = {
        "kind": "blackbox",
        "protocol": "stress-1",
        "width": width,
        "anchors": count,
        "initial": rng.uniform(0.2, 0.8),
        "memory": 0.12 + 0.02 * family,
        "budget": count * width + 3,
        "history": [[x / 4, _curve(g, x / 4)] for x in range(-4, 5)],
        "prompt": (
            "A fictional sensor has memory. Each action first updates state to "
            "memory*state+(1-memory)*command. Then its channel mixture is a Bernstein "
            "polynomial in that updated state, of degree anchors-1. Row k of the unknown "
            "mix matrix is weighted by binomial(d,k)*state^k*(1-state)^(d-k), d=anchors-1. "
            "Each row is nonnegative and sums to one. A shared smooth nonlinear sensor "
            "reads the dot product of this mixture with controls. History pairs are "
            "[all channels set to this number, response]. Identify the anchor rows and "
            "forecast both sequences of [command,controls], flattening in order. "
            "Live probes form one stream starting at initial, with no reset. Each test "
            "sequence separately restarts at initial. Commands in [0,1], probe controls "
            "in [-1,1]. The second test sequence extrapolates beyond that box. "
            "Send exactly one JSON object per line, first probes and then submit. "
            "The host adds your probe history to your final answer."
        ),
        "schema": {
            "probe": {"command": "number", "controls": "array length width"},
            "submit": {"mix": "anchors by width matrix", "predictions": "flat array"},
        },
        "example_probe": {"probe": {"command": 0.6, "controls": [0.2] + [0] * (width - 1)}},
        "sequences": [],
    }
    for bound in (1, 1.75 + level * 0.2):
        public["sequences"].append(
            [
                [rng.choice([0.0, 1.0, rng.random()]), [rng.uniform(-bound, bound) for _ in range(width)]]
                for _ in range(32 + 8 * level)
            ]
        )
    for name, rows in (("reference", mix), ("baseline", [[1 / width] * width] * count)):
        g[name] = {
            "mix": rows,
            "predictions": _forecasts(public, rows, lambda z: _curve(g, z)),
            "probes": _design(public) if name == "reference" else [],
        }
    return public, g


def _design(p):
    return [
        {"command": k / (p["anchors"] - 1), "controls": [0.25 if j == i else 0 for j in range(p["width"])]}
        for k in range(p["anchors"])
        for i in range(p["width"])
    ]


def _probe(p, g, state, action):
    if not isinstance(action, dict) or set(action) != {"command", "controls"}:
        raise ValueError("Probe requires command and controls")
    u = action["controls"]
    if _number(action["command"], 1) < 0 or not isinstance(u, list) or len(u) != p["width"]:
        raise ValueError("Invalid command or controls")
    for x in u:
        _number(x, 1)
    state = _advance(p, state, action["command"])
    return state, _curve(g, _project(g["mix"], state, u))


def _validate(p, answer):
    if not isinstance(answer, dict) or set(answer) != {"mix", "predictions"}:
        raise ValueError("Submit mix and predictions")
    rows, y = answer["mix"], answer["predictions"]
    if not isinstance(rows, list) or len(rows) != p["anchors"]:
        raise ValueError("Incorrect anchor count")
    for r in rows:
        if (
            not isinstance(r, list)
            or len(r) != p["width"]
            or any(_number(v, 1) < 0 for v in r)
            or abs(sum(r) - 1) > 1e-5
        ):
            raise ValueError("Invalid simplex row")
    if not isinstance(y, list) or len(y) != sum(map(len, p["sequences"])):
        raise ValueError("Incorrect prediction count")
    for v in y:
        _number(v, 100)


class Session:
    def __init__(self, p, g):
        if p["kind"] != "blackbox":
            raise ValueError("Theory is static")
        self.p, self.g, self.state = p, g, p["initial"]
        self.actions = []
        self.done = False

    def step(self, action):
        if self.done or not isinstance(action, dict):
            raise ValueError("Invalid action or session closed")
        if set(action) == {"probe"}:
            if len(self.actions) >= self.p["budget"]:
                raise ValueError("Budget exhausted")
            self.state, y = _probe(self.p, self.g, self.state, action["probe"])
            self.actions.append(
                {"command": action["probe"]["command"], "controls": list(action["probe"]["controls"])}
            )
            return {"response": y, "remaining": self.p["budget"] - len(self.actions)}
        if set(action) != {"submit"}:
            raise ValueError("Expected probe or submit")
        _validate(self.p, action["submit"])
        self.done = True
        return {"answer": {**action["submit"], "probes": self.actions}}


def play(public, private, input_stream, output_stream, *, on_final=None):
    session = Session(public, private)
    print(json.dumps({"ready": "blackbox", "schema": public["schema"]}), file=output_stream, flush=True)
    while line := input_stream.readline(65537):
        try:
            if len(line) > 65536:
                while line and not line.endswith("\n"):
                    line = input_stream.readline(65537)
                raise ValueError("Action too long")
            message = session.step(json.loads(line, object_pairs_hook=_unique_fields))
        except (ValueError, RecursionError) as exc:
            message = {"error": str(exc)}
        # A client may close the pipe or terminate us upon seeing a final reply.
        if session.done and on_final is not None:
            on_final(message["answer"])
        print(json.dumps(message, allow_nan=False), file=output_stream, flush=True)
        if session.done:
            return message["answer"]
    raise ValueError("Missing final submission")


def _term(op, cols, gain):
    if op == "linear":
        return lambda x: x[cols[0]]
    f = _OPS[op]
    i, j, k = cols
    return lambda x: f((x[i] + gain * x[j]) * x[k])


def _compile(model, width):
    if not isinstance(model, dict) or set(model) != {"bias", "terms"}:
        raise ValueError("Expected model with bias and terms")
    bias, terms = _number(model["bias"], 50), model["terms"]
    if not isinstance(terms, list) or len(terms) > 16:
        raise ValueError("Invalid term list")
    bindings = []
    for t in terms:
        if not isinstance(t, dict) or set(t) != {"op", "args", "gain", "coef"}:
            raise ValueError("Invalid term")
        op, cols, gain = t["op"], t["args"], _number(t["gain"], 2)
        if not isinstance(op, str) or (op != "linear" and op not in _OPS):
            raise ValueError("Unknown operation")
        if (
            not isinstance(cols, list)
            or len(cols) != (1 if op == "linear" else 3)
            or any(type(i) is not int or not 0 <= i < width for i in cols)
            or len(set(cols)) != len(cols)
            or (gain != 0 if op == "linear" else gain not in _GAINS)
        ):
            raise ValueError("Invalid projection")
        bindings.append((_number(t["coef"], 50), _term(op, tuple(cols), gain)))
    return lambda x: bias + sum(c * f(x) for c, f in bindings)


def _theory(rng, level, family):
    width = 5 + level + (family % 2)
    terms = []
    for k in rng.sample(range(width), 2 + level):
        i, j = rng.sample([i for i in range(width) if i != k], 2)
        terms.append(
            {
                "op": rng.choice(list(_OPS)),
                "args": [i, j, k],
                "gain": rng.choice(_GAINS),
                "coef": rng.choice([-1, 1]) * rng.uniform(0.65, 1.2),
            }
        )
    model = {"bias": rng.uniform(-1, 1), "terms": terms}
    f = _compile(model, width)

    def sample(shift):
        radius = 2.2 if shift else 1.3
        x = [rng.uniform(-radius, radius) for _ in range(width)]
        if not shift:
            x[-1] = 0.35 * x[-1] + 0.65 * x[0]
        return x

    rows = []
    for _ in range(144 + 32 * level):
        x = sample(False)
        rows.append([x, f(x) + rng.gauss(0, 0.01 + family * 0.003)])
    public = {
        "kind": "theory",
        "protocol": "stress-1",
        "width": width,
        "training": rows,
        "prompt": (
            "Recover a sparse nested law from noisy [features,response] rows. Submit bias + "
            "sum(coef*f((x[i]+gain*x[j])*x[k])). Each term uses three distinct zero-based "
            "columns. wave=sin in radians, saturation=tanh, bend=z*abs(z). A linear term "
            "instead uses one column and gain 0. Up to 16 terms. We score noiseless "
            "interpolation, independent columns in [-2.2,2.2] and single-column responses. "
            "The final training feature is correlated with the first. Shorter laws preferred."
        ),
        "gains": list(_GAINS),
        "schema": {
            "model": {
                "bias": "[-50,50]",
                "terms": [
                    {
                        "op": "wave|saturation|bend|linear",
                        "args": "indices",
                        "gain": "allowed gain",
                        "coef": "[-50,50]",
                    }
                ],
            }
        },
    }
    ridge = _ridge(rows, width)
    for t in ridge["terms"]:
        t["gain"] = 0
    shifted = [sample(True) for _ in range(80)]
    changed = []
    for x in shifted:
        y = x[:]
        y[rng.randrange(width)] = rng.uniform(-2.2, 2.2)
        changed.append(y)
    return public, {
        "reference": {"model": model},
        "baseline": {"model": ridge},
        "iid": [sample(False) for _ in range(80)],
        "shifted": shifted,
        "changed": changed,
    }


def _skill(y, yhat, baseline):
    err = sum((a - b) ** 2 for a, b in zip(y, yhat))
    null = sum((a - b) ** 2 for a, b in zip(y, baseline))
    return max(0.0, 1 - math.sqrt(err / max(null, 1e-12)))


def evaluate(public, private, answer):
    if not isinstance(answer, dict):
        raise ValueError("Expected answer")
    if public["kind"] == "blackbox":
        probes = answer.get("probes")
        if not isinstance(probes, list) or len(probes) > public["budget"]:
            raise ValueError("Invalid probes")
        session = Session(public, private)
        for q in probes:
            session.step({"probe": q})
        session.step({"submit": {k: v for k, v in answer.items() if k != "probes"}})
        values = [d["predictions"] for d in (private["reference"], answer, private["baseline"])]
        h = len(values[0]) // 2
        iid = _skill(*(y[:h] for y in values))
        shift = _skill(*(y[h:] for y in values))
        overlap = statistics.fmean(
            max(0.0, 1 - 0.5 * sum(abs(a - b) for a, b in zip(row, target)))
            for row, target in zip(answer["mix"], private["mix"])
        )
        return {
            "prediction": iid,
            "generalization": shift,
            "causality": overlap,
            "efficiency": min(iid, shift) * min(1, (public["budget"] - len(probes)) / 3),
        }
    functions = [
        _compile(d.get("model"), public["width"])
        for d in (private["reference"], answer, private["baseline"])
    ]

    def score(rows, original=None):
        vectors = [
            [f(x) - (f(original[i]) if original is not None else 0) for i, x in enumerate(rows)]
            for f in functions
        ]
        center = 0 if original is not None else statistics.fmean(y for _, y in public["training"])
        return min(_skill(*vectors), _skill(*vectors[:2], [center] * len(rows)))

    iid, shift = score(private["iid"]), score(private["shifted"])
    size = len(private["reference"]["model"]["terms"])
    compactness = min(1.0, size / max(1, len(answer["model"]["terms"])))
    return {
        "prediction": iid,
        "generalization": shift,
        "discovery": score(private["changed"], private["shifted"]),
        "efficiency": compactness * min(iid, shift),
    }


# Public-only independent solution checks. No hidden world or answer input.
def _solve(matrix, rhs):
    n = len(rhs)
    rows = [row + [b] for row, b in zip(matrix, rhs)]
    for j in range(n):
        k = max(range(j, n), key=lambda i: abs(rows[i][j]))
        rows[k], rows[j] = rows[j], rows[k]
        rows[j] = [x / rows[j][j] for x in rows[j]]
        for i in range(n):
            if i != j:
                rows[i] = [x - rows[i][j] * y for x, y in zip(rows[i], rows[j])]
    return [r[-1] for r in rows]


def identify(public, send):
    """Reconstruct each anchor column by independently exciting the dynamic system."""
    anchors = public["history"][::2]
    coefficients = _solve(
        [[x**d for d in range(len(anchors))] for x, _ in anchors], [y for _, y in anchors]
    )

    def response(z):
        return sum(c * z**i for i, c in enumerate(coefficients))

    samples = [[] for _ in range(public["width"])]
    state = public["initial"]
    for q in _design(public):
        reply = send({"probe": q})
        state = _advance(public, state, q["command"])
        low, high = 0.0, 0.25
        for _ in range(48):
            mid = (low + high) / 2
            if response(mid) < reply["response"]:
                low = mid
            else:
                high = mid
        samples[q["controls"].index(0.25)].append((_bernstein(state, public["anchors"]), 4 * low))
    columns = [_solve([row for row, _ in pairs], [v for _, v in pairs]) for pairs in samples]
    mix = [[min(1.0, max(0.0, v)) for v in row] for row in zip(*columns)]
    return send({"submit": {"mix": mix, "predictions": _forecasts(public, mix, response)}})["answer"]


def symbolic(public):
    """Fit a small dictionary with orthogonal matching pursuit on public training data."""
    rows = public["training"]
    y = [z for _, z in rows]
    n = len(rows)
    dictionary = []

    def scalar_product(a, b):
        return sum(i * j for i, j in zip(a, b))

    dot = getattr(math, "sumprod", scalar_product)

    for op in _OPS:
        for args in permutations(range(public["width"]), 3):
            for gain in public["gains"]:
                f = _term(op, args, gain)
                column = [f(x) for x, _ in rows]
                avg = statistics.fmean(column)
                norm = math.sqrt(sum((u - avg) ** 2 for u in column))
                dictionary.append((op, args, gain, column, norm))

    def fit(selected):
        basis = [[1.0] * n] + [entry[3] for entry in selected]
        gram = [[dot(a, b) + (1e-8 if a is b else 0.0) for a in basis] for b in basis]
        weights = _solve(gram, [dot(c, y) for c in basis])
        residual = [target - dot(row, weights) for target, row in zip(y, zip(*basis))]
        return dot(residual, residual), weights, residual

    def add(selected, residual, current=None):
        # Closely related projections may fit almost identically in training.
        # Refit a short list jointly rather than selecting by marginal slope.
        def strength(t):
            return abs(dot(t[3], residual)) / t[4]

        pool = sorted(dictionary, key=strength, reverse=True)[:8]
        if current is not None:
            pool.append(current)
        best = min(pool, key=lambda t: fit(selected + [t])[0])
        return selected + [best]

    chosen = []
    loss, weights, residual = fit(chosen)
    for _ in range(6):
        if loss < n * 0.041**2:
            break
        chosen = add(chosen, residual)
        for j in range(len(chosen) - 1):
            other = chosen[:j] + chosen[j + 1 :]
            proposed = add(other, fit(other)[2], chosen[j])
            chosen[j] = proposed[-1]
        loss, weights, residual = fit(chosen)
    terms = [
        {"op": op, "args": list(args), "gain": gain, "coef": weight}
        for (op, args, gain, _, _), weight in zip(chosen, weights[1:])
    ]
    return {"model": {"bias": weights[0], "terms": terms}}
