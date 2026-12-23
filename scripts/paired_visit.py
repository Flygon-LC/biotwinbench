"""Rebuild the paired person-level comparisons from local records only."""

import argparse
import math
import random
from pathlib import Path
from statistics import fmean, quantiles

from biotwinbench.challenge import visit_engine as engine
from biotwinbench.challenge.twin_v2 import read, serialized

from .build_visit import ROOT, build
from .transport_visit import analyze

SEED = 23122026
RESAMPLES = 2000
CHECKS = ("original", "combined", "reference", "ridge", "local", "neutral")


def compare(rows):
    size = len(rows)
    # Keep the three outcomes together, including the no-change errors
    # used to re-estimate both denominators in every resample.
    columns = [
        [list(col) for col in zip(*(row[j] for row in rows), strict=True)]
        for j in range(len(engine.CHANNELS))
    ]

    def score(indices):
        scores = []
        for series in columns:
            losses = []
            for col in series:
                error = [col[i] for i in indices]
                raw = math.fsum(x * x for x in error) / size
                losses.append((raw, max(0, raw - (math.fsum(error) / size) ** 2)))
            b, v = losses[0]
            scores.append([25 * b / (b + m) + 75 * v / (v + s) for m, s in losses])
        points = dict(
            zip(engine.METHODS, map(fmean, zip(*scores, strict=True)), strict=True)
        )
        return {key: points["calibrated"] - points[key] for key in CHECKS}

    estimates = score(range(size))
    rng = random.Random(SEED)
    draws = [score(rng.choices(range(size), k=size)) for _ in range(RESAMPLES)]
    out = {}
    for k, delta in estimates.items():
        cuts = quantiles([d[k] for d in draws], n=40, method="inclusive")
        out[k] = {
            "delta": round(delta, 6),
            "lower": round(cuts[0], 6),
            "upper": round(cuts[-1], 6),
        }
    return out


def rebuild(folder):
    packet, moments, model, held = build(folder)
    for name, obj in (("packet", packet), ("moments", moments), ("model", model)):
        if read(ROOT / f"{name}.json") != obj:
            raise ValueError(f"Inconsistent {name}")
    return {
        "n": len(held["additional"]),
        "seed": SEED,
        "resamples": RESAMPLES,
        "paired": compare(held["additional"]),
        "external": analyze(folder),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = serialized(rebuild(args.folder))
    if args.check and raw != (ROOT / "paired.json").read_bytes():
        raise ValueError("Paired report changed")
    print(raw.decode(), end="")
