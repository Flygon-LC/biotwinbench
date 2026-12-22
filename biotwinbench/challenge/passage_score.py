"""Predeclared prediction loss, comparison models and future draw for aging-passages-1."""

from statistics import fmean

from .passage_program import FEATURES, LINES, WINDOWS, inputs


def beacon_round(commit_time):
    """First drand default network round at least two minutes after submission lock."""
    return 1 + (commit_time + 120 - 1595431050 + 29) // 30


def controls(packet):
    """Persistence and linear extrapolation, same early-data interval for both."""
    results = {"persistence": {}, "trend": {}}
    for line in LINES:
        early = packet["early"][line]
        env = inputs(early, int(line in "ABC"))
        intercept = {}
        for key in FEATURES:
            center = fmean(int(p) for p, row in early.items() if key in row)
            intercept[key] = env["avg_" + key] - center * env["slope_" + key]
        for method, series in results.items():
            series[line] = {}
            for p in range(23, 33):
                medians = {
                    k: env[k]
                    if method == "persistence"
                    else max(0, intercept[k] + env["slope_" + k] * p)
                    for k in FEATURES
                }
                series[line][p] = {"center": medians, "radius": packet["scales"]}
    return results


def loss(error, radius, scale):
    """Weighted interval score with one central 80% interval and median."""
    return (0.5 * error + 0.1 * (2 * radius + 10 * max(0, error - radius))) / (
        1.5 * scale
    )


def score(predictions, observations, scales):
    cells = []
    for line in LINES:
        for key in FEATURES:
            for start, end in WINDOWS:
                observed = observations[line]
                visits = [
                    p for p in range(start, end + 1) if key in observed.get(str(p), {})
                ]
                if not visits:
                    continue
                truth = fmean(observed[str(p)][key] for p in visits)
                center = fmean(predictions[line][p]["center"][key] for p in visits)
                radius = fmean(predictions[line][p]["radius"][key] for p in visits)
                cells.append(
                    {
                        "line": line,
                        "feature": key,
                        "start": start,
                        "passages": visits,
                        "observed": truth,
                        "center": center,
                        "radius": radius,
                        "loss": loss(abs(center - truth), radius, scales[key]),
                    }
                )
    per_line = {
        line: {
            key: fmean(
                c["loss"] for c in cells if c["line"] == line and c["feature"] == key
            )
            for key in FEATURES
        }
        for line in LINES
    }
    by_feature = {key: fmean(row[key] for row in per_line.values()) for key in FEATURES}
    return {
        "score": fmean(by_feature.values()),
        "by_feature": by_feature,
        "by_line": {line: fmean(row.values()) for line, row in per_line.items()},
        "cells": cells,
    }
