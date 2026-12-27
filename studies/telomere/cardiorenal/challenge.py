"""Checks proposed after observing the primary all-cause results."""

from dataclasses import replace

import numpy as np

from .analysis import MODES, boot, compare, paired
from .sources import YEARS


def cause_panels(panels, code):
    return [replace(p, y=p.y * (p.cause[:, None] == code)) for p in panels]


def analyze(panels, extended, older, reps=600):
    extended_weights = boot(extended, reps)
    original_weights = boot(panels, reps)
    tests = {
        "expanded": (extended, extended_weights, MODES[:7]),
        "heart": (cause_panels(panels, "001"), original_weights, ("cystatin", "joint")),
        "cancer": (
            cause_panels(panels, "002"),
            original_weights,
            ("cystatin", "joint"),
        ),
        "older": (
            [panels[0], *older[1:]],
            [x[:1] for x in boot([panels[0], *older[1:]], 1)],
            MODES[:7],
        ),
    }
    report = {}
    rel = {}
    for name, (data, weights, modes) in tests.items():
        scores = {str(year): {} for year in YEARS[1:]}
        result = {
            str(year): {"n": len(p.x), "events": int(p.y[:, 1].sum()), "models": {}}
            for year, p in zip(YEARS[1:], data[1:], strict=True)
        }
        for mode in modes:
            info, draws = compare(data, weights, mode)
            for year, r, arr in zip(YEARS[1:], info, draws):
                result[str(year)]["models"][mode] = r
                scores[str(year)][mode] = arr
        if name != "older":
            for k, losses in scores.items():
                result[k]["contrasts"] = paired(losses)
                if name in ("heart", "cancer"):
                    rel[name, k] = 100 * (1 - losses["joint"] / losses["cystatin"])
        report[name] = {
            "train_n": len(data[0].x),
            "train_events": int(data[0].y[:, 1].sum()),
            "tests": result,
        }
    report["difference"] = {}
    for k in ("2001", "2003"):
        delta = rel["heart", k] - rel["cancer", k]
        report["difference"][k] = {
            "relative_gain_difference_pp": delta[0],
            "ci": np.quantile(delta[1:], [0.025, 0.975]),
        }
    return report
