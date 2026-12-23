"""Unranked, participant-level check of two clinical 2.0 components.

Use the pinned sources documented in spec/v2_clinical.md and spec/v2_ipop.md.
Run after grading, from the checkout, against a verified archive. Write only
aggregate results to stdout. No benchmark score or training data is changed.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import re
from pathlib import Path
from statistics import fmean, pstdev, quantiles

if __package__:
    from . import build_v2_clinical as clinic
    from . import build_v2_ipop as stanford
else:
    import build_v2_clinical as clinic
    import build_v2_ipop as stanford

DRAWS = 2000
SEED = 42
# Inputs retain every channel. The longitudinal component excludes immune targets.
ENDPOINTS = {
    "longitudinal": {"comet": (0, 1), "pbc": (0, 1, 2, 3), "ipop": (0, 1, 2, 3, 4)},
    "coupling": {"ipop": (0, 1, 2, 3, 4, 5)},
}


def standardized(train, test):
    early = [row for visits in train for row in visits[:2]]
    columns = list(zip(*early, strict=True))
    means = [fmean(col) for col in columns]
    scales = [pstdev(col) for col in columns]

    def transform(group):
        return [
            [
                [(x - m) / s for x, m, s in zip(row, means, scales, strict=True)]
                for row in visits
            ]
            for visits in group
        ]

    return transform(train), transform(test)


def cohorts(comet, pbc, ipop):
    """Reuse the locked selection rules. Retain individual visits only in memory."""
    lung = clinic.lung
    matrix = comet / lung.MATRIX
    for path, digest in ((matrix, lung.MATRIX_SHA256), (pbc, clinic.PBC_SHA256)):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected source digest")
    probes = lung.annotation(comet / "GPL15207.txt")
    with gzip.open(matrix, "rt", encoding="latin1") as f:
        records, used = lung.read_matrix(f, probes)
        if probes != used:
            raise ValueError("Incomplete COMET probe set")
        lungs = clinic.comet_visits(records)
    with pbc.open(newline="", encoding="utf-8") as f:
        livers = clinic.pbc_visits(csv.DictReader(f))
    result = {}
    for name, cohort in (("comet", lungs), ("pbc", livers)):
        train, test = clinic.split(name, cohort)
        result[name] = standardized(
            [cohort[k] for k in train], [cohort[k] for k in test]
        )
    meta = stanford._metadata(stanford._source(ipop, stanford.VISITS))
    stream = io.StringIO(stanford._source(ipop, stanford.CLINICAL))
    series = stanford.trajectories(meta, list(csv.DictReader(stream, delimiter="\t")))
    result["ipop"] = standardized(*stanford.split(series))
    sizes = {k: (len(a), len(b)) for k, (a, b) in result.items()}
    if sizes != {"comet": (24, 24), "pbc": (72, 73), "ipop": (27, 27)}:
        raise ValueError("Clinical selection differs from the frozen cohort sizes")
    return result


def simulate(history, model, target, *, masked=False, disconnected=False):
    """Run the actual recurrence on just the two input measurements."""
    previous, current = map(list, history)
    if masked:
        previous[target] = current[target] = 0.0
    out = []
    for _ in range(2):
        change = [v - u for u, v in zip(previous, current, strict=True)]
        future = []
        for i, value in enumerate(current):
            columns = (i,) if disconnected else range(len(current))
            delta = math.fsum(
                model["a"][i][j] * current[j] + model["b"][i][j] * change[j]
                for j in columns
            )
            future.append(value + model["bias"][i] + delta)
        previous, current = current, future
        out.append(current[target])
    return out


def local_ridge(train, target, masked):
    """Fit each horizon directly to the two own measurements, with centered columns."""
    x, y, first, second = zip(*([row[target] for row in p] for p in train), strict=True)
    if masked:
        return [(fmean(values), 0.0, 0.0) for values in (first, second)]
    mx, my = fmean(x), fmean(y)
    x = [v - mx for v in x]
    y = [v - my for v in y]

    def product(a, b):
        return fmean(u * v for u, v in zip(a, b, strict=True))

    xx, yy, xy = product(x, x) + 0.25, product(y, y) + 0.25, product(x, y)
    det = xx * yy - xy**2
    fits = []
    for values in (first, second):
        m = fmean(values)
        centered = [v - m for v in values]
        xz, yz = product(x, centered), product(y, centered)
        a = (yy * xz - xy * yz) / det
        b = (xx * yz - xy * xz) / det
        fits.append((m - a * mx - b * my, a, b))
    return fits


def errors(split, model, targets, masked):
    """One mean squared error per person, over both horizons and selected channels."""
    train, test = split
    fits = {i: local_ridge(train, i, masked) for i in targets}
    output = {k: [] for k in ("full", "disconnected", "persistence", "local")}
    for person in test:
        history = person[:2]
        trial = {k: [] for k in output}
        for i in targets:
            forecasts = {
                "full": simulate(history, model, i, masked=masked),
                "disconnected": simulate(
                    history, model, i, masked=masked, disconnected=True
                ),
                "persistence": [0.0 if masked else history[1][i]] * 2,
                "local": [
                    c + a * history[0][i] + b * history[1][i] for c, a, b in fits[i]
                ],
            }
            for name, estimate in forecasts.items():
                trial[name].extend(
                    (pred - person[h][i]) ** 2 for h, pred in enumerate(estimate, 2)
                )
        for name, values in output.items():
            values.append(fmean(trial[name]))
    return output


def compare(groups):
    """Equal cohort weights. Each draw reuses participant indices for every method."""
    methods = tuple(next(iter(groups.values())))
    sizes = {k: len(g["full"]) for k, g in groups.items()}
    if any(len(group[m]) != sizes[k] for k, group in groups.items() for m in methods):
        raise ValueError("Inconsistent number of paired errors")

    def rms(selection):
        return {
            m: math.sqrt(
                fmean(
                    fmean(groups[k][m][i] for i in indices)
                    for k, indices in selection.items()
                )
            )
            for m in methods
        }

    point = rms({k: range(n) for k, n in sizes.items()})
    rng = random.Random(SEED)
    differences = {m: [] for m in methods if m != "full"}
    for _ in range(DRAWS):
        sample = rms({k: rng.choices(range(n), k=n) for k, n in sizes.items()})
        for m, values in differences.items():
            values.append(sample["full"] - sample[m])
    paired = {}
    for m, deltas in differences.items():
        q = quantiles(deltas, n=40, method="inclusive")
        paired[m] = {
            "difference": round(point["full"] - point[m], 9),
            "p025": round(q[0], 9),
            "p975": round(q[-1], 9),
        }
    return {"rms": {k: round(v, 9) for k, v in point.items()}, "full_minus": paired}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(archive, data):
    board = read(archive / "results.json")
    saved = read(archive / "diagnostics.json")["entries"]
    manifest = read(archive / "manifest.json")
    entries = {}
    max_delta = 0.0
    for row in board["rows"]:
        if row["rank"] is None:
            continue
        slug = row["slug"]
        if not re.fullmatch("[a-z0-9_-]+", slug) or slug in entries:
            raise ValueError("Invalid submission slug")
        raw = (archive / "submissions" / (slug + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][slug]:
            raise ValueError("Submission digest mismatch")
        answer = json.loads(raw)
        if answer["packet_id"] != board["packet_id"]:
            raise ValueError("Submission packet mismatch")
        estimates = {}
        archived = {
            "full": saved[slug]["full"],
            "disconnected": saved[slug]["uncoupled"],
            "persistence": saved["reference"]["full"],
            "local": saved["local"]["full"],
        }
        for component, panels in ENDPOINTS.items():
            estimates[component] = compare(
                {
                    k: errors(
                        data[k], answer["cohorts"][k], targets, component == "coupling"
                    )
                    for k, targets in panels.items()
                }
            )
            for m, v in estimates[component]["rms"].items():
                ref = archived[m][component]["rms"]
                if not math.isclose(v, ref, rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError(f"RMS mismatch for {slug} {component} {m}")
                max_delta = max(max_delta, abs(v - ref))
        entries[slug] = estimates
    if not entries:
        raise ValueError("No ranked submissions")
    return {
        "packet_id": board["packet_id"],
        "test_n": {k: len(split[1]) for k, split in data.items()},
        "draws": DRAWS,
        "seed": SEED,
        "scope": "Unranked direct RMS in training SDs, equal cohort weights. Negative differences favor the full model. Paired participant percentiles within each cohort hold fits fixed. They exclude selection and refitting uncertainty and cannot establish causal coupling or population effects.",
        "max_abs_archive_rms_difference": round(max_delta, 9),
        "entries": entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "comet", "pbc", "ipop"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    report = check(args.archive, cohorts(args.comet, args.pbc, args.ipop))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
