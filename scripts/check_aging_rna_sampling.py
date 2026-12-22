"""Resample held-out donor clusters, keeping all predictions frozen.

From an installed checkout: python -m scripts.check_aging_rna_sampling DIRECTORY
where DIRECTORY contains the three public GTEx files used by build_aging_rna.
"""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import fmean, quantiles

from biotwinbench.simulators import aging_rna
from scripts.build_aging_rna import GENES, read_inputs


def _donors(groups, values, systems):
    # Each cluster carries all tissues and both markers for a given donor.
    by_band = [{} for _ in aging_rna.BANDS]
    for system, meta in systems.items():
        for i, donors in enumerate(by_band):
            for donor, cols in groups[meta["tissue"], "test", i].items():
                donors.setdefault(donor, {})[system] = {
                    gene: fmean(math.log2(1 + values[gene][c]) for c in cols)
                    for gene in GENES
                }
    return by_band


def _contrasts(by_band, draws, systems):
    means = {g: {s: [] for s in systems} for g in GENES}
    for donors, weights in zip(by_band, draws, strict=True):
        for system in systems:
            sample = [
                (donors[k][system], w)
                for k, w in weights.items()
                if system in donors[k]
            ]
            if not sample:
                return None
            n = sum(w for _, w in sample)
            for gene in GENES:
                avg = math.fsum(row[gene] * w for row, w in sample) / n
                means[gene][system].append(avg)
    return {
        g: {s: [x - v[0] for x in v[1:]] for s, v in rows.items()}
        for g, rows in means.items()
    }


def _difference(contrasts, rows, other):
    return fmean(
        abs(x - rows[s]["predictions"]["coupled"][i])
        - abs(x - rows[s]["predictions"][other][i])
        for s, values in contrasts.items()
        for i, x in enumerate(values, 1)
    )


def check(directory):
    groups, values, _ = read_inputs(directory)
    report = aging_rna.validate()
    systems = aging_rna.load_panel()["systems"]
    by_band = _donors(groups, values, systems)
    if sum(len(b) for b in by_band) != report["donors"]["test"]:
        raise ValueError("Held-out donor count mismatch")
    original = _contrasts(by_band, [Counter(b.keys()) for b in by_band], systems)
    methods = ("shared", "linear", "training")
    runs = {g: {m: [] for m in methods} for g in GENES}
    for g, obs in original.items():
        for s, vector in obs.items():
            ref = report["genes"][g]["tissues"][s]["observed"][1:]
            if any(abs(a - b) > 1.1e-9 for a, b in zip(vector, ref, strict=True)):
                raise ValueError("Held-out RNA contrasts disagree with the archive")

    rng = random.Random(42)
    attempts = 2000
    skipped = 0
    ids = [sorted(donors) for donors in by_band]
    for _ in range(attempts):
        sample = [Counter(rng.choices(band, k=len(band))) for band in ids]
        obs = _contrasts(by_band, sample, systems)
        if obs is None:
            skipped += 1
            continue
        for gene, methods_data in runs.items():
            for key, diffs in methods_data.items():
                diffs.append(
                    _difference(obs[gene], report["genes"][gene]["tissues"], key)
                )

    def summarize(diffs):
        q = quantiles(diffs, n=40, method="inclusive")
        return {
            "p025": round(q[0], 7),
            "p500": round(q[19], 7),
            "p975": round(q[-1], 7),
        }

    return {
        "scope": "Exploratory sampling sensitivity of held-out MAE differences. Fitted readouts are fixed. Negative favors tissue calibration.",
        "method": "Within each age band, sample held-out donors with replacement. All their tissues and both genes travel together. Recompute reference means. Omit draws missing any tissue-band combination.",
        "seed": 42,
        "held_out_donors_by_band": list(map(len, by_band)),
        "bands": report["bands"],
        "attempts": attempts,
        "skipped": skipped,
        "coupled_minus": {
            g: {m: summarize(arr) for m, arr in rates.items()}
            for g, rates in runs.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), indent=2, allow_nan=False))
