"""Active, long-horizon and symbolic inference on fictional dimensionless systems."""

from __future__ import annotations

import json
import math
import random
from typing import TextIO

from . import inference_marathon as marathon
from . import inference_theory as theory

SUITES = {
    "blackbox": "BlackBoxBioBench",
    "marathon": "DiscoveryMarathonBench",
    "theory": "TheoryBench",
}


def _number(x, bound):
    if type(x) not in (int, float) or not -bound <= x <= bound:
        raise ValueError(f"Expected a finite number in [-{bound}, {bound}]")
    return x


def _response(world, context, controls):
    # Synchronized historical controls hide which channels actually matter.
    center, slope, bend, skew = world["curves"][context]
    z = sum(a * b for a, b in zip(world["mix"], controls))
    return center + z * (slope + z * (bend + z * skew))


def _blackbox(index, rng):
    level, family = divmod(index, 10)
    width = (8, 14, 20)[level] + family % 3
    active = rng.sample(range(width), 2 + level + family % 2)
    mass = [rng.uniform(0.35, 1.5) if i in active else 0.0 for i in range(width)]
    mix = [m / sum(mass) for m in mass]
    contexts = 4 + level * 2 + family // 3
    curves = []
    history = []
    for i in range(contexts):
        sign = rng.choice([-1, 1])
        offset = rng.uniform(-0.5, 0.5)
        slope = sign * rng.uniform(0.9, 1.6)
        bend = rng.uniform(-0.35, 0.35)
        skew = rng.uniform(-0.25, 0.25) if level or family >= 5 else 0
        curves.append([offset, slope, bend, skew])
    world = {"mix": mix, "curves": curves}
    for i in range(contexts):
        for u in (-1, -0.6, -0.25, 0.0, 0.25, 0.6, 1):
            value = _response(world, i, [u] * width)
            history.append([i, u, round(value, 8)])

    cases, targets = [], []
    for shifted in (False, True):
        for _ in range(16 + 8 * level):
            i = rng.randrange(contexts)
            limit = (1.35 + 0.25 * level) if shifted else 1.0
            controls = [round(rng.uniform(-limit, limit), 6) for _ in range(width)]
            if shifted:
                # Near the corners, where local linear approximations cost most.
                controls = [math.copysign(limit, x) for x in controls]
            cases.append([i, controls])
            targets.append(_response(world, i, controls))
    public = {
        "kind": "blackbox",
        "prompt": (
            "Infer the channel mixture of a fictional scalar response system. In each historical "
            "row [context, common_control, response] all channels moved together. Each context "
            "has its own smooth response to the same unknown nonnegative weighted average of "
            "the controls. Weights sum to 1 and most channels have weight 0. Estimate the "
            "weights, then forecast each [context, controls] case, including the second half "
            "outside the calibration box. You may query mixed controls only inside [-1,1]. "
            "Each probe costs 1. Full efficiency credit through the channel count. "
            "Send one JSON object per line to the evaluator. Finish with a single submission."
        ),
        "schema": {
            "probe": {"context": "integer, zero based", "controls": "array, one per channel"},
            "submit": {"mix": "array, one per channel", "predictions": "array, one per case"},
            "answer": "The evaluator appends probes (list of probe objects) to the submit fields.",
        },
        "width": width,
        "budget": width + 4,
        "history": history,
        "cases": cases,
    }
    probes = [{"context": 0, "controls": [int(i == j) for j in range(width)]} for i in range(width)]
    world["reference"] = {"mix": mix, "predictions": targets, "probes": probes}
    uniform = {**world, "mix": [1 / width] * width}
    world["baseline"] = {
        "mix": uniform["mix"],
        "probes": [],
        "predictions": [_response(uniform, i, x) for i, x in cases],
    }
    return public, world


def _probe(public, private, request):
    if not isinstance(request, dict) or set(request) != {"context", "controls"}:
        raise ValueError("Probe requires context and controls")
    context, controls = request["context"], request["controls"]
    if type(context) is not int or not 0 <= context < len(private["curves"]):
        raise ValueError("Invalid context")
    if not isinstance(controls, list) or len(controls) != public["width"]:
        raise ValueError("Invalid control count")
    return round(_response(private, context, [_number(x, 1) for x in controls]), 8)


def _validate_box(public, private, answer):
    probes, predicted, mix = (answer.get(k) for k in ("probes", "predictions", "mix"))
    if not all(isinstance(v, list) for v in (probes, predicted, mix)):
        raise ValueError("Expected probes, predictions and mix arrays")
    if len(probes) > public["budget"]:
        raise ValueError("Too many probes")
    for request in probes:
        _probe(public, private, request)
    if len(predicted) != len(public["cases"]) or len(mix) != public["width"]:
        raise ValueError("Unexpected output shape")
    if any(_number(w, 1) < 0 for w in mix) or abs(sum(mix) - 1) > 1e-5:
        raise ValueError("Expected nonnegative mixture summing to one")
    for x in predicted:
        _number(x, 100)
    return probes, predicted, mix


def _grade_box(public, private, answer):
    probes, predicted, mix = _validate_box(public, private, answer)
    target = private["reference"]["predictions"]
    baseline = private["baseline"]["predictions"]

    def skill(indices):
        err = sum((predicted[i] - target[i]) ** 2 for i in indices)
        null = sum((baseline[i] - target[i]) ** 2 for i in indices)
        return max(0.0, 1.0 - math.sqrt(err / max(null, 1e-12)))

    half = len(target) // 2
    interp, shift = skill(range(half)), skill(range(half, len(target)))
    overlap = 1 - 0.5 * sum(abs(a - b) for a, b in zip(mix, private["mix"]))
    efficiency = min(1.0, (public["budget"] - len(probes)) / 4)
    return {
        "prediction": interp,
        "generalization": shift,
        "causality": max(0.0, overlap),
        "efficiency": efficiency * min(interp, shift),
    }


def make(suite: str, index: int, seed: int) -> tuple[dict, dict]:
    """Create a challenge. Index controls design, seed controls world realization."""
    if type(index) is not int or not 0 <= index < 30 or suite not in SUITES:
        raise ValueError("Unknown challenge")
    if type(seed) is not int:
        raise ValueError("Expected integer seed")
    rng = random.Random(f"btb-inference-1/{suite}/{index}/{seed}")
    return {"theory": theory.make, "marathon": marathon.make, "blackbox": _blackbox}[suite](index, rng)


def evaluate(public: dict, private: dict, answer: dict) -> dict[str, float]:
    if not isinstance(answer, dict):
        raise ValueError("Answer must be an object")
    return {"theory": theory.evaluate, "marathon": marathon.evaluate, "blackbox": _grade_box}[
        public["kind"]
    ](public, private, answer)


class Session:
    """One in-memory run. Keep the world and this object on the evaluator side."""

    def __init__(self, public, private):
        if public["kind"] not in ("blackbox", "marathon"):
            raise ValueError("TheoryBench takes a static model submission")
        self.public, self.private = public, private
        self.actions = []
        self.done = False
        self.spent = 0

    def step(self, action):
        if self.done or not isinstance(action, dict):
            raise ValueError("Closed session or invalid action")
        if self.public["kind"] == "marathon":
            spend, message = marathon.step(self.public, self.private, self.actions, self.spent, action)
            self.spent += spend
            self.actions.append(dict(action))
            if len(self.actions) == self.public["horizon"]:
                self.done = True
                message["answer"] = {"actions": self.actions}
            return message

        if set(action) == {"probe"}:
            if len(self.actions) >= self.public["budget"]:
                raise ValueError("Probe budget exhausted. Submit forecasts.")
            value = _probe(self.public, self.private, action["probe"])
            self.actions.append(
                {"context": action["probe"]["context"], "controls": list(action["probe"]["controls"])}
            )
            return {"response": value, "remaining": self.public["budget"] - len(self.actions)}
        if set(action) != {"submit"} or not isinstance(action["submit"], dict):
            raise ValueError("Expected probe or submit")
        if set(action["submit"]) != {"mix", "predictions"}:
            raise ValueError("Submit only mix and predictions")
        answer = {**action["submit"], "probes": self.actions}
        _validate_box(self.public, self.private, answer)
        self.done = True
        return {"answer": answer}


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate action field")
    return result


def play(
    public: dict, private: dict, input_stream: TextIO, output_stream: TextIO, *, on_final=None
) -> dict:
    """Run a single JSONL episode. Never return feedback about correctness."""
    session = Session(public, private)
    print(json.dumps({"ready": public["kind"], "schema": public["schema"]}), file=output_stream, flush=True)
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
    raise ValueError("Episode ended before final submission")


def policy(public: dict, private: dict) -> dict:
    """Positive control with access only to the public packet and live replies."""
    send = Session(public, private).step
    if public["kind"] == "marathon":
        return marathon.policy(public, send)["answer"]
    return _calibrate(public, send)


def _calibrate(public, send):
    """Interpolate the shared-control records and isolate channels one at a time."""

    def forecast(i, z):
        anchors = [(x, y) for c, x, y in public["history"] if i == c and abs(x) in (1, 0.25)]
        return sum(y * math.prod((z - a) / (x - a) for a, _ in anchors if a != x) for x, y in anchors)

    # Around zero the curves are locally monotonic. Determine orientation
    # from historical records before projecting a response into mixture space.
    ascending = forecast(0, 0.35) > forecast(0, 0)
    weights = []
    for j in range(public["width"]):
        controls = [0.0] * public["width"]
        controls[j] = 0.35
        y = send({"probe": {"context": 0, "controls": controls}})["response"]
        low, high = 0.0, 0.35
        for _ in range(32):
            mid = (low + high) / 2
            if (forecast(0, mid) < y) == ascending:
                low = mid
            else:
                high = mid
        weights.append(low / 0.35)
    mix = [a / sum(weights) for a in weights]
    preds = [forecast(i, sum(a * b for a, b in zip(mix, x))) for i, x in public["cases"]]
    return send({"submit": {"mix": mix, "predictions": preds}})["answer"]
