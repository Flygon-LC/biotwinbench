"""Rebuild the next-visit benchmark from the pinned local Rancho workbook."""

import argparse
import math
from pathlib import Path
from statistics import fmean

from biotwinbench.challenge import visit_engine as engine
from biotwinbench.challenge.twin_v2 import digest, serialized
from biotwinbench.simulators import physical_dynamics as dynamics

from . import extension_people, personal_simulator

ROOT = Path(__file__).resolve().parents[1] / "evals/visit"


def _features(inputs, method, j):
    age, sex, first, second = inputs
    if method == "level":
        return (second[j],)
    keep = (j,) if method == "local" else range(3)
    return (age, sex, *(second[k] for k in keep), *(second[k] - first[k] for k in keep))


def train(people):
    fits = {
        "calibrated": models_rounded(dynamics.calibrate(people)),
        "neutral": models_rounded(dynamics.calibrate(people, physiology=False)),
    }
    for method in ("level", "local", "ridge"):
        fits[method] = []
        for j in range(3):
            xs = [_features(p[:4], method, j) for p in people]
            ys = [p[4][j] - p[3][j] for p in people]
            fits[method].append(dynamics.regression(xs, ys, [0.1] * len(xs[0])))
    return fits


def predict(fits, age, sex, first, second):
    predictions = {"reference": second}
    for method in ("original", "combined"):
        predictions[method] = personal_simulator.predict(
            first, second, age, sex, method
        )[0]
    for method in ("level", "local", "ridge"):
        predictions[method] = tuple(
            second[j]
            + dynamics.apply(rule, _features((age, sex, first, second), method, j))
            for j, rule in enumerate(fits[method])
        )
    for method in ("calibrated", "neutral"):
        predictions[method] = dynamics.forecast(fits[method], age, sex, first, second)[
            0
        ]
    return predictions


def errors(fits, people):
    for *inputs, target in people:
        predictions = predict(fits, *inputs)
        yield [
            [predictions[m][j] - target[j] for m in engine.METHODS] for j in range(3)
        ]


def crossfit(people):
    for k in range(5):
        fits = train([row for i, row in enumerate(people) if i % 5 != k])
        yield from errors(fits, people[k::5])


def summarize(rows):
    out = {}
    for j, c in enumerate(engine.CHANNELS):
        cols = list(zip(*(r[j] for r in rows), strict=True))

        def product(x, y):
            return round(fmean(a * b for a, b in zip(x, y, strict=True)), 10)

        out[c] = {
            "mean": [round(fmean(col), 10) for col in cols],
            "second": [[product(x, y) for y in cols] for x in cols],
        }
    return out


def build(folder):
    groups = extension_people.panels(folder)
    dev = groups["development"]
    rows = list(crossfit(dev))
    packet = {
        "methods": list(engine.METHODS),
        "n": len(dev),
        "development": summarize(rows),
        "folds": [summarize(rows[i : i + 32]) for i in range(0, len(dev), 32)],
    }
    packet["packet_id"] = digest(serialized(packet))
    fits = train(dev)
    held = {k: list(errors(fits, groups[k])) for k in ("additional", "repeat")}
    moments = {k: summarize(v) for k, v in held.items()}
    return packet, moments, models_rounded(fits["calibrated"]), held


def models_rounded(obj):
    if isinstance(obj, dict):
        return {k: models_rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [models_rounded(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("Invalid calibration")
        return round(obj, 13)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    packet, moments, model, _ = build(args.folder)
    for name, value in (("packet", packet), ("moments", moments), ("model", model)):
        if serialized(value) != (ROOT / f"{name}.json").read_bytes():
            raise ValueError(f"Rebuild mismatch for {name}")
    print("Next-visit packet, model and test moments match.")
