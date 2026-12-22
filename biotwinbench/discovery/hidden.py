"""Independent, evaluator-owned fictional hidden system identification experiment."""

import argparse
import json
import math
import random
import secrets
from pathlib import Path
from statistics import fmean

from .rounds import digest, read, write

WIDTH = 6
GRAMMAR = {
    "leaf": "number in [-1000,1000], or ['x', i] for zero-based column i",
    "unary": "['op', expression] with op abs, sin, cos, tanh, neg or sq",
    "binary": "['op', a, b] with op add, sub, mul, min, max, gt (1 when a>b, else 0)",
    "variadic": "['sum', expression, ...] with at least one operand",
    "limits": "At most 1024 nodes, depth 24, absolute intermediate and output values at most 1e8",
}
OPS = {
    "sin": math.sin,
    "cos": math.cos,
    "abs": abs,
    "neg": lambda a: -a,
    "tanh": math.tanh,
    "sq": lambda a: a * a,
    "min": min,
    "max": max,
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "sub": lambda a, b: a - b,
    "gt": lambda a, b: float(a > b),
}


def compile_model(expression):
    """An explicit instruction tape, without eval, dynamic imports or recursion at runtime."""
    tape = []

    def visit(node, depth):
        if depth > 24 or len(tape) >= 1024:
            raise ValueError("Excess expression size")
        idx = len(tape)
        tape.append(None)
        if type(node) in (int, float) and -1000 <= node <= 1000:
            tape[idx] = ("const", node)
        elif isinstance(node, list) and node and type(node[0]) is str:
            op = node[0]
            if op == "x":
                if (
                    len(node) != 2
                    or type(node[1]) is not int
                    or not 0 <= node[1] < WIDTH
                ):
                    raise ValueError("Invalid input")
                tape[idx] = ("x", node[1])
            else:
                arity = 1 if op in ("abs", "sin", "cos", "neg", "tanh", "sq") else 2
                if op == "sum":
                    if len(node) < 2:
                        raise ValueError("Empty sum")
                elif op not in OPS or len(node) != arity + 1:
                    raise ValueError("Unknown operation or wrong arity")
                tape[idx] = (op, [visit(t, depth + 1) for t in node[1:]])
        else:
            raise ValueError("Invalid expression node")
        return idx

    visit(expression, 1)

    def predict(x):
        values = [0.0] * len(tape)
        for j in range(len(tape) - 1, -1, -1):
            op, args = tape[j]
            if op == "const":
                v = args
            elif op == "x":
                v = x[args]
            elif op == "sum":
                v = sum(values[i] for i in args)
            else:
                v = OPS[op](*(values[i] for i in args))
            if not -1e8 <= v <= 1e8:
                raise ValueError("Model outside numeric bounds")
            values[j] = v
        return values[0]

    return predict


def make(seed):
    rng = random.Random(f"hidden-1/{seed}")
    i, j, k, l, m, n = rng.sample(range(WIDTH), WIDTH)
    slope = rng.choice([-1, 1]) * rng.uniform(0.55, 1.4)
    offset = rng.uniform(-0.5, 0.5)
    a, b, c = [rng.uniform(0.5, 1.2) * rng.choice([-1, 1]) for _ in range(3)]
    jump = rng.choice([-1, 1]) * rng.uniform(1.3, 2.2)
    drift = rng.uniform(0.45, 1.25) * rng.choice([-1, 1])

    def f(x):
        base = a * x[l] + b * x[i] * x[m] + c * x[k] ** 2
        return base + (jump + drift * x[k]) * (x[i] + slope * x[j] > offset)

    def draw(mode, noise=0.0):
        radius = {"sample": 1.0, "probe": 1.5, "shift": 2.0, "reverse": 1.75}[mode]
        x = [rng.uniform(-radius, radius) for _ in range(WIDTH)]
        if mode in ("sample", "reverse"):
            x[n] = 0.15 * x[n] + (0.85 if mode == "sample" else -0.85) * x[k]
        return [x, f(x) + noise * rng.gauss(0, 1)]

    public = {
        "protocol": "hidden-1",
        "prompt": (
            "Infer a predictor of an unknown scalar output from noisy [inputs, reading] pairs. "
            "The probe rows explore a broader input range. Submit one executable expression. "
            "Tests include fresh observations, larger magnitudes (up to 2), and a change in "
            "input correlations. No test inputs or feedback are available during fitting. "
            "Scores compare your RMSE against the best simple fit separately in each setting."
        ),
        "submission": {
            "packet_id": "copy from packet",
            "expression": "single grammar expression",
        },
        "grammar": GRAMMAR,
        "width": WIDTH,
        "observations": [draw("sample", 0.055) for _ in range(196)],
        "probes": [draw("probe", 0.09) for _ in range(28)],
    }
    public["packet_id"] = digest(public)
    private = {
        name: [draw(name) for _ in range(128)]
        for name in ("sample", "shift", "reverse")
    }
    x = [["x", d] for d in range(WIDTH)]
    private["oracle"] = [
        "sum",
        ["mul", a, x[l]],
        ["mul", b, ["mul", x[i], x[m]]],
        ["mul", c, ["sq", x[k]]],
        [
            "mul",
            ["add", jump, ["mul", drift, x[k]]],
            ["gt", ["add", x[i], ["mul", slope, x[j]]], offset],
        ],
    ]
    private["packet_id"] = public["packet_id"]
    return public, private


def _features(x, quadratic):
    return [1.0, *x] + (
        [u * v for i, u in enumerate(x) for v in x[i:]] if quadratic else []
    )


def _fit(xs, y, penalty=0.04):
    design = list(zip(*xs))
    a = [
        [
            sum(x * z for x, z in zip(v, w)) + penalty * (i == j and i != 0)
            for j, w in enumerate(design)
        ]
        + [sum(x * z for x, z in zip(v, y))]
        for i, v in enumerate(design)
    ]
    # Positive definite regularized Gram system.
    for j in range(len(a)):
        a[j] = [u / a[j][j] for u in a[j]]
        for i in range(len(a)):
            if i != j:
                a[i] = [u - a[i][j] * v for u, v in zip(a[i], a[j])]
    return [row[-1] for row in a]


def _dot(coefficients, values):
    return sum(a * b for a, b in zip(coefficients, values))


def _baselines(public):
    rows = public["observations"] + public["probes"]
    xs, y = zip(*rows)
    linear = _fit([_features(x, False) for x in xs], y)
    quad = _fit([_features(x, True) for x in xs], y)

    def local(x):
        distances = sorted(
            (sum((a - b) ** 2 for a, b in zip(x, t)), z) for t, z in rows
        )
        return fmean(z for _, z in distances[:7])

    return {
        "linear": lambda x: _dot(linear, _features(x, False)),
        "quadratic": lambda x: _dot(quad, _features(x, True)),
        "nearest7": local,
    }


def evaluate(public, private, candidate):
    if not isinstance(candidate, dict) or set(candidate) != {"expression", "packet_id"}:
        raise ValueError("Invalid submission")
    packet = digest({k: v for k, v in public.items() if k != "packet_id"})
    if any(d.get("packet_id") != packet for d in (public, private, candidate)):
        raise ValueError("Packet mismatch")
    predict = compile_model(candidate["expression"])
    baselines = _baselines(public)
    result = {}
    for name in ("sample", "shift", "reverse"):
        rows = private[name]

        def rmse(f, rows=rows):
            return math.sqrt(fmean((f(x) - y) ** 2 for x, y in rows))

        null = {k: rmse(f) for k, f in baselines.items()}
        ours = rmse(predict)
        result[name] = {
            "rmse": ours,
            "baseline_rmse": null,
            "skill": 1 - ours / max(1e-12, min(null.values())),
        }
    return {
        "packet_id": packet,
        "splits": result,
        "worst_transfer_skill": min(result[k]["skill"] for k in ("shift", "reverse")),
    }


def control(public):
    """Public-only exploratory fit, scanning candidate partitions of a regression residual."""
    xs, y = zip(*(public["observations"] + public["probes"]))
    base = [_features(x, True) for x in xs]
    weights = _fit(base, y)
    residual = [v - _dot(weights, r) for v, r in zip(y, base)]
    # Search changes in level, including oblique partitions.
    best = []
    for i in range(WIDTH):
        for j in range(i + 1, WIDTH):
            for factor in (
                -2.0,
                -1.5,
                -1.25,
                -1.0,
                -0.75,
                -0.5,
                0.0,
                0.5,
                0.75,
                1.0,
                1.25,
                1.5,
                2.0,
            ):
                ordered = sorted(
                    (x[i] + factor * x[j], r) for x, r in zip(xs, residual)
                )
                running = 0.0
                for k, (value, r) in enumerate(ordered[:-1], 1):
                    running += r
                    if 35 <= k <= len(xs) - 35:
                        score = running**2 / (k * (len(xs) - k))
                        best.append((score, i, j, factor, (value + ordered[k][0]) / 2))
    chosen = None
    seen = set()
    for _, i, j, factor, cut in sorted(best, reverse=True):
        if (i, j, factor) in seen:
            continue
        seen.add((i, j, factor))
        for step in range(-3, 4):
            slope = factor + step * 0.05
            gate = [int(x[i] + slope * x[j] > cut) for x in xs]
            features = [
                row + [h, *(h * v for v in x)] for x, row, h in zip(xs, base, gate)
            ]
            coef = _fit(features, y, penalty=0.4)
            error = sum((v - _dot(coef, r)) ** 2 for v, r in zip(y, features))
            if chosen is None or error < chosen[0]:
                chosen = (error, i, j, slope, cut, coef)
        if len(seen) == 3:
            break
    _, i, j, slope, cut, coef = chosen
    x = [["x", d] for d in range(WIDTH)]
    gate = ["gt", ["add", x[i], ["mul", slope, x[j]]], cut]
    terms = [1.0, *x] + [["mul", a, b] for d, a in enumerate(x) for b in x[d:]]
    terms += [gate] + [["mul", gate, t] for t in x]
    expr = ["sum", *[["mul", c, t] for c, t in zip(coef, terms)]]
    return {"packet_id": public["packet_id"], "expression": expr}


def generate(folder: Path, practice_seed=None):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    public, private = make(
        secrets.randbits(128) if practice_seed is None else practice_seed
    )
    private["mode"] = "blind" if practice_seed is None else "practice"
    write(folder / "public.json", public)
    write(folder / "private.json", private)
    return {"packet_id": public["packet_id"], "mode": private["mode"]}


def grade(folder: Path, model: Path):
    private = read(folder / "private.json")
    public = read(folder / "public.json")
    submitted = read(model, limit=128 * 1024)
    if private["mode"] == "blind":
        # Claim before measuring any hidden response, including numeric errors.
        (folder / "claimed").touch(mode=0o600, exist_ok=False)
    result = evaluate(public, private, submitted)
    result.update(mode=private["mode"], submission_sha256=digest(submitted))
    if private["mode"] == "blind":
        write(folder / "result.json", result)
    return result


def check(draws=4):
    if draws < 1:
        raise ValueError("draws must be positive")
    results = []
    for seed in range(draws):
        p, g = make(seed)
        calibration = evaluate(p, g, control(p))
        oracle = evaluate(
            p, g, {"packet_id": p["packet_id"], "expression": g["oracle"]}
        )
        results.append(
            {
                "practice_seed": seed,
                "public_fit": calibration["worst_transfer_skill"],
                "oracle": oracle["worst_transfer_skill"],
            }
        )
    return {
        "draws": results,
        "mean_public_worst_transfer_skill": fmean(r["public_fit"] for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    new = sub.add_parser("new")
    new.add_argument("folder", type=Path)
    new.add_argument("--practice-seed", type=int)
    fit = sub.add_parser("control")
    fit.add_argument("packet", type=Path)
    fit.add_argument("model", type=Path)
    score = sub.add_parser("grade")
    score.add_argument("folder", type=Path)
    score.add_argument("model", type=Path)
    test = sub.add_parser("check")
    test.add_argument("--draws", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.action == "new":
            result = generate(args.folder, args.practice_seed)
        elif args.action == "grade":
            result = grade(args.folder, args.model)
        elif args.action == "control":
            public = read(args.packet)
            write(args.model, control(public))
            result = {"model": str(args.model), "packet_id": public["packet_id"]}
        else:
            result = check(args.draws)
    except (ValueError, OSError, KeyError, ArithmeticError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
