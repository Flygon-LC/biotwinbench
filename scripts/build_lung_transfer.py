"""Rebuild aggregate bidirectional lung transfer results from four local GEO files.

Run python scripts/build_lung_transfer.py DIRECTORY > evals/lung_transfer.json.
See spec/lung_transfer.md for the design, download links and limitations.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev, quantiles

GENES = ("CDKN2A", "CDKN1A", "LMNB1", "SERPINE1", "IL6", "GDF15")
SOURCES = {
    "GSE47460": ("GSE47460-GPL6480_series_matrix.txt.gz", "GPL6480.annot.gz"),
    "GSE76925": ("GSE76925_series_matrix.txt.gz", "GPL10558.annot.gz"),
}
SHA256 = {
    "GSE47460-GPL6480_series_matrix.txt.gz": "63f6a925b1ef3436e61933d3dc7becc58e108de5bf178af1de30b82f163c7f7e",
    "GSE76925_series_matrix.txt.gz": "ecd79b8fe0d806019454e20c6dcc20e960ce91f9a4095e2802c06cf8322b42f0",
    "GPL10558.annot.gz": "c914fdbe1130906ce3b9c97f5a75280591c89c617c168fb687c641f683e76b45",
    "GPL6480.annot.gz": "aacec81b2d95f183f0827b43e769388a92917811b81920c13ecc8fe148c5a3ab",
}
RIDGE = 0.1
DRAWS = 2000
SEED = 42


def annotation(path):
    probes = {}
    with gzip.open(path, "rt", encoding="latin1") as text:
        for line in text:
            row = line.rstrip("\r\n").split("\t", 3)
            if len(row) >= 3 and row[2] in GENES:
                probes[row[0]] = row[2]
    return probes


def read_matrix(text, probes):
    """Verify column order and align metadata by field, never by row number."""
    characteristics = []
    samples, titles = [], []
    for row in csv.reader(text, delimiter="\t"):
        if not row:
            continue
        if row[0] == "!Sample_characteristics_ch1":
            characteristics.append(row[1:])
        elif row[0] == "!Sample_title":
            titles = row[1:]
        elif row[0] == "!Sample_geo_accession":
            samples = row[1:]
        elif row[0] == "ID_REF":
            if not samples or samples != row[1:] or len(set(samples)) != len(samples):
                raise ValueError("Mismatched or duplicate matrix columns")
            break
    else:
        raise ValueError("Missing matrix header")

    metadata = [
        dict(v.split(": ", 1) for v in col if ": " in v)
        for col in zip(*characteristics, strict=True)
    ]
    rows = defaultdict(list)
    used = {}
    for line in text:
        probe, _, values = line.partition("\t")
        probe = probe.strip('"')
        if probe in probes:
            vector = [float(v) for v in values.split()]
            if probe in used or len(vector) != len(samples):
                raise ValueError("Invalid probe row")
            used[probe] = probes[probe]
            rows[probes[probe]].append(vector)
    if set(rows) != set(GENES):
        raise ValueError("Missing a marker from the frozen panel")
    expression = [[fmean(v) for v in zip(*rows[g], strict=True)] for g in GENES]
    return zip(titles, metadata, zip(*expression, strict=True), strict=True), used


def cohort(directory, study):
    matrix, platform = SOURCES[study]
    with gzip.open(directory / matrix, "rt", encoding="latin1") as text:
        records, probes = read_matrix(text, annotation(directory / platform))
    seen = set()
    features, outcome, post = [], [], []
    cases = []
    for title, meta, markers in records:
        if study == "GSE47460":
            if meta["disease state"] == "Interstitial lung disease":
                continue
            person = title[:8]  # LT plus the six-digit tissue label, excluding lobe
            diagnosis = {"Chronic Obstructive Lung Disease": 1, "Control": 0}[
                meta["disease state"]
            ]
            target = meta["%predicted fev1 (pre-bd)"]
        else:
            person = meta["ID"]
            diagnosis = {"case": 1, "cont": 0}[meta["copd"]]
            target = meta["fev1.pp"]
        if person in seen:
            continue
        seen.add(person)
        age = float(meta["age"])
        female = {"2-Female": 1, "1-Male": 0, "M": 0, "F": 1}[meta["Sex"]]
        row = (age, female, *markers)
        if age < 18 or not all(map(math.isfinite, (*row, float(target)))):
            continue
        features.append(row)
        outcome.append(float(target))
        post.append(float(meta.get("%predicted fev1 (post-bd)", "nan")))
        if diagnosis:
            cases.append(float(target))
    counts = {
        "n": len(outcome),
        "copd": len(cases),
        "mean_fev1_pp": round(fmean(outcome), 6),
        "copd_mean_fev1_pp": round(fmean(cases), 6),
        "controls": len(outcome) - len(cases),
        "female": sum(x[1] for x in features),
        "probes": {g: sorted(p for p in probes if probes[p] == g) for g in GENES},
    }
    return features, outcome, post, counts


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def solve(matrix, rhs):
    """Eliminate an augmented positive definite ridge system (at most 8 by 8)."""
    rows = [[*row, v] for row, v in zip(matrix, rhs, strict=True)]
    for i, row in enumerate(rows):
        pivot = row[i]
        if pivot <= 0:
            raise ValueError("Nonpositive ridge pivot")
        row[:] = [value / pivot for value in row]
        for j, other in enumerate(rows):
            if j != i:
                other[:] = [x - other[i] * y for x, y in zip(other, row, strict=True)]
    return [row[-1] for row in rows]


def standardize(col, reference):
    mean, sd = fmean(reference), pstdev(reference)
    if sd == 0:
        raise ValueError("Constant predictor")
    return [(x - mean) / sd for x in col]


def predict(train, y, test):
    """Expression uses unlabeled target batch moments. Only source outcomes enter."""
    a, b = [], []
    for i, (source, target) in enumerate(
        zip(zip(*train, strict=True), zip(*test, strict=True), strict=True)
    ):
        a.append(standardize(source, source))
        b.append(standardize(target, source if i < 2 else target))
    mu = fmean(y)
    centered = [v - mu for v in y]
    predictions = {"training_mean": [mu] * len(test)}
    for name, width in (("age_sex", 2), ("age_sex_panel", len(a))):
        cols = a[:width]
        gram = [[dot(x, z) / len(y) for z in cols] for x in cols]
        for i in range(width):
            gram[i][i] += RIDGE
        weights = solve(gram, [dot(col, centered) / len(y) for col in cols])
        predictions[name] = [
            mu + dot(weights, row) for row in zip(*b[:width], strict=True)
        ]
    return predictions


def score(y, predictions):
    errors = {
        k: [(est - obs) ** 2 for est, obs in zip(values, y, strict=True)]
        for k, values in predictions.items()
    }
    variance = pstdev(y) ** 2
    metrics = {
        k: {
            "rmse": round(math.sqrt(fmean(v)), 6),
            "r2": round(1 - fmean(v) / variance, 6),
        }
        for k, v in errors.items()
    }
    baseline, panel = errors["age_sex"], errors["age_sex_panel"]
    rng = random.Random(SEED)
    diffs = []
    for _ in range(DRAWS):
        indices = rng.choices(range(len(y)), k=len(y))
        diffs.append(
            math.sqrt(fmean(panel[i] for i in indices))
            - math.sqrt(fmean(baseline[i] for i in indices))
        )
    percentiles = quantiles(diffs, n=40, method="inclusive")
    return {
        "n": len(y),
        "metrics": metrics,
        "panel_minus_age_sex_rmse": round(
            math.sqrt(fmean(panel)) - math.sqrt(fmean(baseline)), 6
        ),
        "paired_95_percentiles": [round(percentiles[i], 6) for i in (0, -1)],
    }


def build(directory):
    for name, digest in SHA256.items():
        with (directory / name).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for {name}")
    data = {k: cohort(directory, k) for k in SOURCES}
    transfers = {}
    for train, test in (("GSE47460", "GSE76925"), ("GSE76925", "GSE47460")):
        x, y, _, _ = data[train]
        target, actual, post, _ = data[test]
        forecasts = predict(x, y, target)
        result = score(actual, forecasts)
        if test == "GSE47460":
            subset = [i for i, val in enumerate(post) if math.isfinite(val)]
            fixed = {k: [v[i] for i in subset] for k, v in forecasts.items()}
            result["matched_pre_bd"] = score([actual[i] for i in subset], fixed)
            result["matched_post_bd"] = score([post[i] for i in subset], fixed)
        transfers[f"{train}_to_{test}"] = result
    return {
        "target": "FEV1 percent predicted",
        "penalty": RIDGE,
        "target_bootstrap": {"draws": DRAWS, "seed": SEED},
        "cohorts": {k: record[3] for k, record in data.items()},
        "transfers": transfers,
        "passed_both_directions": all(
            r["paired_95_percentiles"][1] < 0
            and r["metrics"]["age_sex_panel"]["r2"] > 0
            for r in transfers.values()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(build(parser.parse_args().directory), indent=2, allow_nan=False))
