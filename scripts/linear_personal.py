"""Exploratory physical control. Can a linear copy replace simulator features?"""

import argparse
from copy import deepcopy
from math import fsum

from biotwinbench.challenge import personal, personal_engine
from biotwinbench.challenge.twin_v2 import serialized


def replacement(panel):
    """Map [1, early clinical features, simulator, outcomes] to a new design.

    Fit each projected feature by least squares on the development histories.
    Keep the development scaling, penalty and prior of the feature being replaced.
    """
    m = panel["moment"]
    clinical = [0]
    predictions = []
    for index, name in enumerate(panel["features"], 1):
        block = name.split(":")[0]
        if block in {"demo", "level", "change"}:
            clinical.append(index)
        elif block in {"original", "combined"}:
            predictions.append(index)
        else:
            raise ValueError("Unexpected physical feature")
    covariance = [[m[i][j] for j in clinical] for i in clinical]
    transform = [[float(i == j) for j in range(len(m))] for i in range(len(m))]
    for i in predictions:
        coefficients = personal_engine.solve(covariance, [m[j][i] for j in clinical])
        transform[i] = [0.0] * len(m)
        for j, value in zip(clinical, coefficients, strict=True):
            transform[i][j] = value
    return transform


def transform_moment(matrix, transform):
    """E[(Tu)(Tu)ᵀ] from E[uuᵀ]. The same T is used for both populations."""

    def dot(a, b):
        return fsum(x * y for x, y in zip(a, b, strict=True))

    left = [[dot(t, col) for col in zip(*matrix, strict=True)] for t in transform]
    return [[dot(row, t) for t in transform] for row in left]


def level_only(packet, held):
    """Refit fixed ridge on the intercept and last reading of that outcome."""
    panels = {}
    for name, panel in packet["panels"].items():
        m = panel["moment"]
        errors, baseline = [], []
        for j, target in enumerate(panel["targets"]):
            col = 1 + panel["features"].index("level:" + target.split(":")[1])
            y = 1 + len(panel["features"]) + j
            row = [0.0] * len(m)
            row[y] = -1.0
            baseline.append(personal_engine.losses(held[name], row))
            # Center the slope and intercept using only development means.
            row[col] = (m[col][y] - m[0][col] * m[0][y]) / (
                m[col][col] - m[0][col] ** 2 + 0.1
            )
            row[0] = m[0][y] - row[col] * m[0][col]
            errors.append(personal_engine.losses(held[name], row))
        panels[name] = personal_engine.summarize(errors, baseline)["score"]
    return {"parts": panels, "score": personal_engine.weighted(panels)}


def grip_refit(packet, held, answer):
    """Match the original policy's lightest grip projection penalty without those inputs."""
    altered = deepcopy(answer)
    panel = packet["panels"]["physical"]
    for target, rule in zip(
        panel["targets"], altered["models"]["physical"], strict=True
    ):
        if not target.endswith(":grip"):
            continue
        features = panel["features"]
        penalty = min(
            rule["penalty"][i]
            for i, feature in enumerate(features)
            if feature.startswith(("original:grip", "combined:grip"))
        )
        for label in ("level:grip", "change:grip"):
            rule["penalty"][features.index(label)] = penalty
    return personal_engine.evaluate(packet, altered, held, "restricted")["parts"][
        "physical"
    ]


def compare(root):
    packet, manifest, held, _ = personal.verify(root)
    panel = packet["panels"]["physical"]
    transform = replacement(panel)
    new_panel = panel | {"moment": transform_moment(panel["moment"], transform)}
    new_packet = packet | {"panels": packet["panels"] | {"physical": new_panel}}
    new_held = held | {"physical": transform_moment(held["physical"], transform)}
    scores = {}
    programs = personal.programs(root, packet, manifest)
    for slug, (answer, mode) in programs.items():
        if mode != "full":
            continue
        scores[slug] = {
            name: personal_engine.evaluate(p, answer, h, fit)["parts"]["physical"]
            for name, p, h, fit in (
                ("original_features", packet, held, "full"),
                ("linear_copy", new_packet, new_held, "full"),
                ("no_simulator", packet, held, "restricted"),
            )
        }
    return {
        "packet_id": packet["packet_id"],
        "scope": "Exploratory checks designed after scoring. No rank impact.",
        "last_reading_only": level_only(packet, held),
        "fable_physical_without_simulator_lighter_grip_penalty": grip_refit(
            packet, held, programs["fable"][0]
        ),
        "physical": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = personal.default_root()
    raw = serialized(compare(root))
    if args.check and (root / "linear.json").read_bytes() != raw:
        raise SystemExit("Changed linear control")
    print(raw.decode(), end="")
