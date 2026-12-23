"""Aggregate same-person observations. No row or identifier leaves this process."""

import argparse
import gzip
import math
from pathlib import Path
from statistics import fmean, pstdev

from biotwinbench.challenge import personal_engine as e
from biotwinbench.challenge.twin_v2 import digest, serialized
from scripts import build_lung_change as lung
from scripts import build_transfer as transfer
from scripts import build_v2_clinical as clinical
from scripts import build_v3_physical as physical
from scripts import personal_simulator as sim

ROOT = Path("evals/personal")
TRIAL = "56b3b93d9cd629580524908652fb09588ec5f54f520f837cb2f89c4bd7a8dd97"


def panel(groups, features, names, times):
    """Each row has predictors, starting levels, follow-up levels in raw units."""
    x, start, _end = zip(*groups[0], strict=True)
    centers = list(map(fmean, zip(*x, strict=True)))
    scales = list(map(pstdev, zip(*x, strict=True)))
    units = list(map(pstdev, zip(*start, strict=True))) * len(times)
    if len(features) != len(scales) or min(scales + units) <= 0:
        raise ValueError("Invalid training design")

    def prepare(group):
        out = []
        for inputs, initial, later in group:
            z = [(v - c) / s for v, c, s in zip(inputs, centers, scales, strict=True)]
            y = [
                (v - a) / s
                for v, a, s in zip(later, initial * len(times), units, strict=True)
            ]
            if not all(map(math.isfinite, z + y)):
                raise ValueError("Non-finite value")
            out.append([1.0, *z, *y])
        return out

    train, test = map(prepare, groups)
    return (
        {
            "features": features,
            "targets": [f"{t}:{k}" for t in times for k in names],
            "train": len(train),
            "test": len(test),
            "moment": transfer.moment(train),
            "units": [round(x, 10) for x in units],
            "center": [round(x, 10) for x in centers],
            "scale": [round(x, 10) for x in scales],
        },
        transfer.moment(test),
        test,
    )


def delta(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def california(folder):
    people = sim.baseline(folder)
    groups = physical.build(folder)["trajectory"]
    projected = {k: [] for k in sim.MODES}

    def convert(records, held):
        out = []
        for person, (a, b, c, d) in records.items():
            age, sex = people[person]
            predictors = (age, float(sex), *b, *delta(b, a))
            for mode in sim.MODES:
                u, v = sim.predict(a, b, age, sex, mode)
                predictors += delta(u, b) + delta(v, b)
                if held:
                    projected[mode].append(delta(u, b) + delta(v, b))
            out.append((predictors, b, c + d))
        return out

    names = ["grip", "lean", "fat"]
    labels = ["demo:age", "demo:sex"] + [
        f"{role}:{n}" for role in ("level", "change") for n in names
    ]
    labels += [f"{mode}:{n}{t}" for mode in sim.MODES for t in (4, 8) for n in names]
    return panel(
        [convert(g, i) for i, g in enumerate(groups)], labels, names, ["4y", "8y"]
    ), projected


def lungs(folder):
    path = folder / lung.MATRIX
    if digest(path.read_bytes()) != lung.MATRIX_SHA256:
        raise ValueError("Changed GEO matrix")
    probes = lung.annotation(folder / "GPL15207.txt")
    with gzip.open(path, "rt", encoding="latin1") as stream:
        records, used = lung.read_matrix(stream, probes)
    if used != probes:
        raise ValueError("Missing probes")
    records = list(records)
    people = clinical.comet_visits(records)
    history = {}
    for _, meta, genes in records:
        key = meta["comet_id"]
        if key in people and meta["follow-up time"] in ("Baseline", "4mo"):
            history[key, meta["follow-up time"]] = (meta, tuple(genes))

    def row(key):
        a, b, c, d = [v[:2] for v in people[key]]
        meta, first = history[key, "Baseline"]
        _, now = history[key, "4mo"]
        features = (
            float(meta["age"]),
            float({"F": 1, "M": 0}[meta["gender"]]),
            *b,
            *delta(b, a),
            *now,
            *delta(now, first),
        )
        return features, b, c + d

    names = ["FVC", "DLCO"]
    labels = ["demo:age", "demo:sex"] + [
        f"{k}:{x}" for k in ("level", "change") for x in names
    ]
    labels += [f"{k}:{x}" for k in ("marker", "markerChange") for x in lung.GENES]
    return panel(
        [[row(key) for key in group] for group in clinical.split("comet", people)],
        labels,
        names,
        ["4mo", "8mo"],
    )


def trial_rows(book):
    def sheet(name):
        stream = book[name].values
        header = next(stream)
        out = {}
        for r in stream:
            if all(v is None for v in r):
                continue
            key, group = r[:2]
            if key is None or group not in ("PLA", "AS") or key in out:
                raise ValueError("Invalid trial ID or group")
            # Two ambiguous BMI columns are never read.
            out[key] = {k: v for k, v in zip(header, r, strict=True) if k != "pre_BMI"}
        return out

    body = sheet("Measurements of sarcopenia")
    blood = sheet("Blood parameters")
    if body.keys() != blood.keys() or len(body) != 61:
        raise ValueError("Trial sheets do not align")
    groups = ([], [])
    for key, r in body.items():
        lab = blood[key]
        if r["group"] != lab["group"]:
            raise ValueError("Inconsistent arm")
        if not 60 <= r["age"] <= 75:
            continue

        def values(prefix, r=r):
            return tuple(
                float(r[prefix + k])
                for k in (
                    "Handgrip strength_kg",
                    "Total lean mass_kg",
                    "Knee extension strength_kg",
                    "Timed up and go test_seconds",
                )
            )

        start = values("pre_")
        markers = tuple(
            float(lab["pre_" + k])
            for k in ("IL-6_pg/ml", "TNF-α_pg/ml", "GSH_µ mol/L", "GSSG_µ mol/L")
        )
        groups[int(r["group"] == "AS")].append(
            ((r["age"], *start, *markers), start, values("pst_"))
        )
    if list(map(len, groups)) != [30, 30]:
        raise ValueError("Unexpected eligible arm sizes")
    return groups


def trial(folder):
    import openpyxl

    path = folder / "trial.xlsx"
    if digest(path.read_bytes()) != TRIAL:
        raise ValueError("Trial input changed")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        groups = trial_rows(book)
    finally:
        book.close()
    names = ["grip", "lean", "knee", "TUG"]
    labels = (
        ["demo:age"]
        + ["level:" + x for x in names]
        + ["marker:" + x for x in ("IL6", "TNFa", "GSH", "GSSG")]
    )
    return panel(groups, labels, names, ["12wk"])


def build(folder):
    first, projected = california(folder)
    groups = {"physical": first, "lung": lungs(folder), "trial": trial(folder)}
    packet = {"weights": e.WEIGHTS, "panels": {k: v[0] for k, v in groups.items()}}
    packet["packet_id"] = digest(serialized(packet))
    return (
        packet,
        {k: v[1] for k, v in groups.items()},
        {k: v[2] for k, v in groups.items()},
        projected,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for name, out in zip(("packet", "moments"), build(args.folder)):
        if serialized(out) != (ROOT / f"{name}.json").read_bytes():
            raise SystemExit(f"Changed {name}")
    print("Development and held-out summaries match.")
