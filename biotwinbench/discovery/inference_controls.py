"""Public-information shortcut checks. Run with python -m biotwinbench.discovery.inference_controls."""

import argparse
import json
from collections import defaultdict
from itertools import combinations, permutations
from statistics import fmean

from . import inference
from . import inference_marathon as marathon
from . import inference_theory as theory
from .scoring import METRICS, assess


def passive_box(p):
    # Assume equal channel weights and linear context response.
    history = {(i, x): y for i, x, y in p["history"]}
    pred = [history[i, 0] + fmean(v) * (history[i, 1] - history[i, -1]) / 2 for i, v in p["cases"]]
    return {"predictions": pred, "mix": [1 / p["width"]] * p["width"], "probes": []}


def fixed_schedule(p, send):
    """Spend a fixed share per epoch, incorporating incoming reliable replies."""
    for block in p["epochs"]:
        sensors = block["sensors"]
        choices = [j for j, s in enumerate(sensors) if not s["dropout"] and not s["flip"]]
        start = block["start"]
        states = list(range(len(p["profiles"][start])))
        count = p["budget"] // (2 * len(p["epochs"]))
        for t in range(start, block["end"]):
            reply = send(
                {
                    "sensor": choices[t - start] if t - start < count else None,
                    "state": states[0],
                    "prediction": fmean(p["profiles"][t][i] for i in states),
                    "note": "Unscheduled state, average compatible hypotheses",
                }
            )
            for obs in reply["observations"]:
                if obs["source"] >= start:
                    mapping = sensors[obs["sensor"]]["mapping"]
                    states = [i for i in states if mapping[i] == obs["reading"]]
    return reply["answer"]


def symbolic(p):
    """Eight steps of matching pursuit over the public dictionary."""
    y_bar = fmean(y for _, y in p["training"])
    residual = [y - y_bar for _, y in p["training"]]
    columns = []
    for op, (arity, func, _) in theory.OPS.items():
        combine = permutations if op == "gated" else combinations
        for args in combine(range(p["width"]), arity):
            values = [func(*(x[i] for i in args)) for x, _ in p["training"]]
            mean = fmean(values)
            centered = [v - mean for v in values]
            scale = sum(v * v for v in centered)
            if scale > 1e-8:
                columns.append((centered, mean, scale, op, args))
    terms = []
    for _ in range(8):
        best = None
        gain = 0.0
        for v, mean, scale, op, args in columns:
            dot = sum(a * b for a, b in zip(v, residual))
            if dot**2 / scale > gain:
                gain = dot**2 / scale
                best = (dot / scale, v, mean, op, args)
        if best is None:
            break
        weight, v, mean, op, args = best
        terms.append({"op": op, "args": list(args), "coef": weight})
        y_bar -= weight * mean
        residual = [r - weight * x for r, x in zip(residual, v)]
    return {"model": {"bias": y_bar, "terms": terms}}


def _run_controls(p, send):
    if p["kind"] == "blackbox":
        yield "no_probes", passive_box(p)
        yield "one_hot", inference._calibrate(p, send())
    elif p["kind"] == "marathon":
        yield "fixed_schedule", fixed_schedule(p, send())
        yield "adaptive", marathon.policy(p, send())["answer"]
    else:
        yield "linear_ridge", {"model": theory._ridge(p["training"], p["width"])}
        yield "matching_pursuit", symbolic(p)


def check(seed, indices=range(30)):
    rows = defaultdict(list)
    for suite in inference.SUITES:
        for idx in indices:
            public, private = inference.make(suite, idx, seed)
            case = dict(
                id=f"{suite}-{idx + 1:02}",
                suite=suite,
                form="A",
                tier=("discovery", "research", "breakthrough")[idx // 10],
                public=public,
                private=private,
                metrics=METRICS[suite],
            )
            for name, answer in _run_controls(public, lambda: inference.Session(public, private).step):
                result = assess(case, {"confidence": 0.5, "answer": answer})
                if result["status"] != "ok":
                    raise ValueError(f"Invalid control {suite}/{idx}/{name}")
                rows[f"{suite}/{name}"].append(result)
    return {
        k: dict(
            n=len(group),
            passed=sum(r["passed"] for r in group),
            mean_quality=round(fmean(r["quality"] for r in group), 4),
        )
        for k, group in rows.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=181)
    args = parser.parse_args()
    print(json.dumps(check(args.seed), indent=2))
