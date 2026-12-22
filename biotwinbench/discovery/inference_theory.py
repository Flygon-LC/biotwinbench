"""Bounded symbolic forecasting language with no user-supplied code execution."""

from __future__ import annotations

import math
import statistics

# Arity, function, symbolic expression shared between the DSL and the prompt.
OPS = {
    "linear": (1, lambda x: x, "x"),
    "square": (1, lambda x: x * x, "x*x"),
    "tanh": (1, math.tanh, "tanh(x)"),
    "sine": (1, math.sin, "sin(x) in radians"),
    "hinge": (1, lambda x: max(0, x), "max(0,x)"),
    "interaction": (2, lambda x, y: x * y, "x*y"),
    "gated": (2, lambda x, y: x * max(0, y), "x*max(0,y)"),
    "contrast": (2, lambda x, y: (x - y) ** 2, "(x-y)^2"),
    "saturation": (2, lambda x, y: math.tanh(x + y), "tanh(x+y)"),
    "wave": (2, lambda x, y: math.sin(x * y), "sin(x*y)"),
    "triple": (3, lambda x, y, z: x * y * z, "x*y*z"),
}
MAX_TERMS = 16


def _coef(x):
    if type(x) not in (int, float) or not -50 <= x <= 50:
        raise ValueError("Expected a finite scalar in [-50,50]")
    return x


def compile_model(model: dict, width: int):
    """Return a closed evaluator over a validated immutable term list."""
    if not isinstance(model, dict) or set(model) != {"bias", "terms"}:
        raise ValueError("Model requires bias and terms")
    bias, terms = _coef(model["bias"]), model["terms"]
    if not isinstance(terms, list) or len(terms) > MAX_TERMS:
        raise ValueError("Expected at most 16 terms")
    bindings = []
    for t in terms:
        if not isinstance(t, dict) or set(t) != {"op", "args", "coef"}:
            raise ValueError("Term requires op, args, coef")
        name, args = t["op"], t["args"]
        if not isinstance(name, str) or name not in OPS:
            raise ValueError("Unknown operation")
        n, op, _ = OPS[name]
        if not isinstance(args, list) or len(args) != n:
            raise ValueError("Wrong operation arity")
        if any(type(i) is not int or not 0 <= i < width for i in args):
            raise ValueError("Invalid feature index")
        bindings.append((_coef(t["coef"]), op, tuple(args)))

    def forecast(x):
        return bias + sum(c * op(*(x[i] for i in cols)) for c, op, cols in bindings)

    return forecast


def _ridge(rows: list, width: int):
    """Linear ridge with an unpenalized intercept and small fixed L2 shrinkage."""
    n = width + 1
    aug = [[0.0] * (n + 1) for _ in range(n)]
    for x, y in rows:
        v = [1.0, *x, y]
        for i in range(n):
            for j in range(n + 1):
                aug[i][j] += v[i] * v[j]
    for i in range(1, n):
        aug[i][i] += 1.0
    # Gram + ridge is positive definite.
    for i in range(n):
        aug[i] = [a / aug[i][i] for a in aug[i]]
        for j in range(n):
            if j != i:
                aug[j] = [a - aug[j][i] * b for a, b in zip(aug[j], aug[i])]
    return {
        "bias": aug[0][-1],
        "terms": [{"op": "linear", "args": [j], "coef": aug[j + 1][-1]} for j in range(width)],
    }


def make(index, rng):
    level, family = divmod(index, 10)
    width = (6, 10, 14)[level]
    count = 3 + level + family % 2
    forced = list(OPS)[1:][family]
    pool = [key for key in OPS if key != forced]
    names = [forced, *rng.sample(pool, count - 1)]
    model = {"bias": rng.uniform(-0.7, 0.7), "terms": []}
    for op in names:
        model["terms"].append(
            {
                "op": op,
                "args": rng.sample(range(width), OPS[op][0]),
                "coef": rng.choice([-1, 1]) * rng.uniform(0.5, 1.6),
            }
        )
    f = compile_model(model, width)
    order = rng.sample(range(width), width)

    def sample(shift):
        scale = 2.4 if shift else 1.25
        x = [rng.uniform(-scale, scale) for _ in order]
        if not shift:
            for j in range(0, width - 1, 3):
                # A proxy may look very useful over the training distribution.
                x[order[j + 1]] = x[order[j]] * 0.85 + rng.gauss(0, 0.24 - level * 0.06)
        return [round(t, 7) for t in x]

    def row():
        x = sample(False)
        noise = rng.gauss(0, (0.015, 0.03, 0.06)[level])
        return [x, round(f(x) + noise, 7)]

    rows = [row() for _ in range(96 + 32 * level)]
    public = {
        "kind": "theory",
        "prompt": (
            "Discover a sparse executable law of a fictional system from noisy [features, value] "
            "observations. Submit a model computing bias + sum(coef * op(args)). Input indices "
            "are zero based. Operations take one, two or three columns in x,y,z order. "
            "Some features correlate in training. Evaluate transfer to independent columns "
            "in [-2.4,2.4], random single-column changes and fresh in-distribution samples. "
            "We score against the noiseless law relative to a linear ridge fit and the training "
            "mean. Prefer short equations. No Python, strings of code or data lookups."
        ),
        "width": width,
        "training": rows,
        "operations": {key: {"arity": n, "formula": desc} for key, (n, _, desc) in OPS.items()},
        "schema": {
            "model": {
                "bias": "[-50,50]",
                "terms": [
                    {"op": "operation name", "args": ["column index for each argument"], "coef": "[-50,50]"}
                ],
            }
        },
        "max_terms": MAX_TERMS,
    }
    iid = [sample(False) for _ in range(48)]
    shifted = [sample(True) for _ in range(48)]
    changed = []
    for x in shifted:
        y = x.copy()
        y[rng.randrange(width)] = rng.uniform(-2.4, 2.4)
        changed.append(y)
    return public, {
        "reference": {"model": model},
        "baseline": {"model": _ridge(rows, width)},
        "iid": iid,
        "shifted": shifted,
        "changed": changed,
    }


def evaluate(public, private, answer):
    width = public["width"]
    ours = compile_model(answer.get("model"), width)
    true = compile_model(private["reference"]["model"], width)
    ridge = compile_model(private["baseline"]["model"], width)
    avg = statistics.fmean(y for _, y in public["training"])

    def skill(rows, before=None):
        loss = linear_loss = constant_loss = 0
        for i, x in enumerate(rows):

            def value(f):
                return f(x) if before is None else f(x) - f(before[i])

            target = value(true)
            loss += (value(ours) - target) ** 2
            linear_loss += (value(ridge) - target) ** 2
            constant_loss += ((avg if before is None else 0.0) - target) ** 2
        # One unit of credit requires a perfect prediction. Tying the better
        # of two simple baselines earns zero incremental predictive skill.
        return max(0.0, 1 - math.sqrt(loss / max(1e-12, min(linear_loss, constant_loss))))

    interp = skill(private["iid"])
    transfer = skill(private["shifted"])
    changes = skill(private["changed"], private["shifted"])
    complexity = len(answer["model"]["terms"])
    reference_size = len(private["reference"]["model"]["terms"])
    return {
        "prediction": interp,
        "generalization": transfer,
        "discovery": changes,
        "efficiency": min(interp, transfer) * min(1, reference_size / max(1, complexity)),
    }
