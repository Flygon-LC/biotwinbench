"""Rebuild the aggregate COMET-IPF comparison from two local GEO files.

See spec/lung_change.md for the inputs and spec/lung_change_plan.md for the design.
"""

import argparse
import gzip
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev, quantiles

if __package__:
    from .build_lung_transfer import GENES, dot, read_matrix, solve
else:
    from build_lung_transfer import GENES, dot, read_matrix, solve

MATRIX = "GSE132607_series_matrix.txt.gz"
MATRIX_SHA256 = "a877aaa84f4c30e8e73f6548206a36432c5a4e6e82275e3f9fdbd05b4c8ff9a2"
TABLE_SHA256 = "708b367671a480bb06984c9c48db24a84acee66e917ae754d47c5ee25466bf96"
HORIZONS = ("4mo", "8mo", "12mo")
OUTCOMES = ("fvc_pp", "dlco_pp")
CLINICAL = ("age", "female", "smoker", *OUTCOMES)
RIDGE = 0.1
DRAWS = 2000
SEED = 42


def annotation(path):
    """Pin the GPL table, excluding the growing list of study/sample links."""
    probes = {}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith(b"!platform_table_begin"):
                break
        else:
            raise ValueError("Missing platform table")
        header = next(stream).rstrip(b"\r\n")
        digest.update(header + b"\n")
        index = header.split(b"\t").index(b"Gene Symbol")
        for line in stream:
            if line.startswith(b"!platform_table_end"):
                break
            row = line.rstrip(b"\r\n")
            digest.update(row + b"\n")
            fields = row.split(b"\t", index + 1)
            gene = fields[index].decode("latin1")
            if gene in GENES:
                probes[fields[0].decode("ascii")] = gene
        else:
            raise ValueError("Incomplete platform table")
    if digest.hexdigest() != TABLE_SHA256:
        raise ValueError("Unexpected GPL15207 annotation table SHA-256")
    return probes


def pair_visits(records):
    """Keep one baseline predictor vector per person. Follow-ups supply outcomes only."""
    visits = defaultdict(dict)
    baseline = {}
    for _, meta, markers in records:
        person, visit = meta["comet_id"], meta["follow-up time"]
        if not person or visit not in ("Baseline", *HORIZONS):
            raise ValueError("Invalid participant or visit")
        if visit in visits[person]:
            raise ValueError("Duplicate visit")
        function = tuple(float(meta.get(k, "nan")) for k in OUTCOMES)
        visits[person][visit] = function
        if visit == "Baseline":
            age = float(meta.get("age", "nan"))
            female = {"F": 1, "M": 0}.get(meta.get("gender"))
            smoker = float(meta.get("smoker", "nan"))
            if age >= 18 and female is not None and smoker in (0, 1):
                x = (age, female, smoker, *function, *markers)
                if all(map(math.isfinite, x)):
                    baseline[person] = x

    pairs = {t: [] for t in HORIZONS}
    complete = 0
    for person, x in baseline.items():
        initial = visits[person]["Baseline"]
        included = 0
        for visit in HORIZONS:
            follow = visits[person].get(visit)
            if follow and all(map(math.isfinite, follow)):
                change = tuple(a - b for a, b in zip(follow, initial, strict=True))
                pairs[visit].append((x, change))
                included += 1
        complete += included == len(HORIZONS)
    counts = {
        "distinct_ids": len(visits),
        "observed_visits": {
            t: sum(t in v for v in visits.values()) for t in ("Baseline", *HORIZONS)
        },
        "complete_baselines": len(baseline),
        "eligible_all_horizons": complete,
    }
    return pairs, counts


def forecast(train, y, held):
    """Predict one held-out change, standardizing even binary flags on train only."""
    mu = fmean(y)
    centered = [v - mu for v in y]
    columns, point = [], []
    for col, value in zip(zip(*train, strict=True), held, strict=True):
        mean, sd = fmean(col), pstdev(col)
        if sd:
            columns.append([(v - mean) / sd for v in col])
            point.append((value - mean) / sd)
    gram = [[dot(a, b) / len(y) for b in columns] for a in columns]
    for i, row in enumerate(gram):
        row[i] += RIDGE
    beta = solve(gram, [dot(col, centered) / len(y) for col in columns])
    return mu + dot(point, beta)


def leave_one_out(x, y):
    if len(x) != len(y) or len(y) < 2:
        raise ValueError("Need at least two complete pairs")
    return [
        forecast(x[:i] + x[i + 1 :], y[:i] + y[i + 1 :], held)
        for i, held in enumerate(x)
    ]


def score(x, y):
    estimates = {
        "unchanged": [0] * len(y),
        "clinical": leave_one_out([v[: len(CLINICAL)] for v in x], y),
        "panel": leave_one_out(x, y),
    }
    variance = pstdev(y) ** 2
    errors, metrics = {}, {}
    for name, pred in estimates.items():
        residual = [a - b for a, b in zip(pred, y, strict=True)]
        errors[name] = [v * v for v in residual]
        mse = fmean(errors[name])
        metrics[name] = {
            "rmse": round(math.sqrt(mse), 6),
            "mae": round(fmean(map(abs, residual)), 6),
            "r2": round(1 - mse / variance, 6) if variance else None,
        }
    panel, clinical = errors["panel"], errors["clinical"]
    rng = random.Random(SEED)
    diffs = []
    for _ in range(DRAWS):
        sample = rng.choices(range(len(y)), k=len(y))
        diffs.append(
            math.sqrt(fmean(panel[i] for i in sample))
            - math.sqrt(fmean(clinical[i] for i in sample))
        )
    bounds = quantiles(diffs, n=40, method="inclusive")
    return {
        "mean_change": round(fmean(y), 6),
        "nonzero_changes": sum(v != 0 for v in y),
        "metrics": metrics,
        "panel_minus_clinical_rmse": round(
            math.sqrt(fmean(panel)) - math.sqrt(fmean(clinical)), 6
        ),
        "paired_95_percentiles": [round(bounds[i], 6) for i in (0, -1)],
        "panel_improves": fmean(panel) < min(variance, fmean(errors["unchanged"]))
        and bounds[-1] < 0,
    }


def build(directory):
    with (directory / MATRIX).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MATRIX_SHA256:
            raise ValueError("Unexpected GSE132607 matrix SHA-256")
    probes = annotation(directory / "GPL15207.txt")
    with gzip.open(directory / MATRIX, "rt", encoding="latin1") as stream:
        records, used = read_matrix(stream, probes)
        if used != probes:
            raise ValueError("Missing annotated probe in the expression matrix")
        pairs, counts = pair_visits(records)
    results = {}
    for visit, rows in pairs.items():
        x, changes = zip(*rows, strict=True)
        results[visit] = {"n": len(rows)}
        for i, name in enumerate(OUTCOMES):
            results[visit][name] = score(x, [c[i] for c in changes])
    return {
        "series": "GSE132607",
        "units": "follow-up minus baseline, percentage points of predicted function",
        "clinical_features": CLINICAL,
        "probes": {g: sorted(p for p in probes if probes[p] == g) for g in GENES},
        "penalty": RIDGE,
        "paired_resampling": {"draws": DRAWS, "seed": SEED},
        "counts": counts,
        "horizons": results,
        "passed_both_12mo": all(results["12mo"][k]["panel_improves"] for k in OUTCOMES),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(build(parser.parse_args().directory), indent=2, allow_nan=False))
