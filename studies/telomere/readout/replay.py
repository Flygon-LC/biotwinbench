"""Rebuild every reported score without exporting participant records."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import assay, cells, families, mixture, sources

HERE = Path(__file__).resolve().parent
AUDIT = "490e02a9b09a1053db2244f72c06b0997cb6675806201bc0f94821426e967820"


def calculate(cache, fetch=False):
    if sha256((HERE / "AUDIT.md").read_bytes()).hexdigest() != AUDIT:
        raise ValueError("Audit record changed")
    if sha256((HERE / "MIXTURE.md").read_bytes()).hexdigest() != mixture.PLAN:
        raise ValueError("Mixture plan changed")
    raw = sources.verify(cache, fetch)
    study = sources.cohorts(raw["cohorts.csv"])
    nettle = sources.nettle(raw["nettle.csv"])
    weights = sources.dutch(raw["dutch.xml"])
    return {
        "plan": sources.PLAN,
        "audit": AUDIT,
        "cohorts": assay.primary(study),
        "paired": assay.paired(study, nettle),
        "calibration": assay.calibration(study, nettle),
        "weights": weights,
        "twins": families.analyze(raw["satsa.xlsx"], weights),
        "composition": mixture.evaluate(raw["bee.xlsx"]),
        "cells": cells.evaluate(raw["ratts.pdf"], weights["both"]["own"]),
    }


def render(results):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return round(float(x), 8)
        if isinstance(x, np.integer):
            return int(x)
        return x

    return json.dumps(clean(results), sort_keys=True, indent=2, allow_nan=False) + "\n"


def main():
    from . import view

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    cfg = p.parse_args()
    report = calculate(cfg.cache, cfg.fetch)
    if render(report) != (HERE / "results.json").read_text():
        raise ValueError("Mismatch in one or more aggregates")
    view.check()
    print("Six source files, plans, aggregate scores and offline demo agree.")
    for key in ("cohorts", "twins", "composition"):
        print(
            key,
            "passed the scientific comparison"
            if report[key]["passed"]
            else "did not pass the scientific comparison",
        )


if __name__ == "__main__":
    main()
