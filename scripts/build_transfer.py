"""Rebuild 3.0 development and held-out second moments from the pinned releases."""

import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

from biotwinbench.challenge import transfer_engine as engine
from biotwinbench.challenge.twin_v2 import digest, serialized
from scripts import (
    build_v2_clinical,
    build_v2_crypt,
    build_v3_physical,
    build_v3_vitals,
)
from scripts import build_v2_ipop as ipop

ROOT = Path("evals/transfer_v3")
CHANNELS = {
    "trajectory": ["grip_kg", "subtotal_lean_kg", "subtotal_fat_kg"],
    "mobility": ["grip_kg", "log_up_and_go_s"],
    "systems": ["log_bilirubin", "albumin", "log_platelets"],
    "vitals": [
        "heart_rate",
        "oxygen_saturation",
        "mean_arterial_pressure",
        "respiratory_rate",
    ],
}


def blood(folder):
    source = (folder / "pbcseq.csv").read_bytes()
    if (
        digest(source)
        != "03aca2f2e449c388b14ec130383654a09d91240f85f935ce364d206c8e848aed"
    ):
        raise ValueError("Mayo input changed")
    mayo = build_v2_clinical.pbc_visits(csv.DictReader(io.StringIO(source.decode())))
    train = {k: tuple(v[:3] for v in vs) for k, vs in mayo.items()}
    visits = ipop._metadata(ipop._source(folder, ipop.VISITS))
    rows = csv.DictReader(
        io.StringIO(ipop._source(folder, ipop.CLINICAL)), delimiter="\t"
    )

    # Apply the same healthy four-visit time grid to three common channels.
    # The v2 selector expects six slots, so repeat the triplet and discard duplicates.
    def adapt(row):
        cols = [row[k] for k in ("TBIL", "ALB", "PLT")]
        return row | dict(zip(ipop.NAMES, cols * 2, strict=True))

    series = ipop.trajectories(visits, [adapt(row) for row in rows])
    test = {
        k: tuple((math.log(v[0]), v[1], math.log(v[2])) for v in vs)
        for k, vs in series.items()
    }
    return train, test


def physical_vectors(group):
    """One coordinate system per population. Only observed history sets its scale."""
    visits = list(group.values())
    steps = len(visits[0]) // 2
    early = list(zip(*(v for seq in visits for v in seq[:steps]), strict=True))
    center = list(map(fmean, early))
    scale = list(map(pstdev, early))
    vectors = [
        [1.0]
        + [(x - a) / b for v in seq for x, a, b in zip(v, center, scale, strict=True)]
        for seq in visits
    ]
    return vectors, scale


def moment(vectors):
    columns = list(zip(*vectors, strict=True))
    return [
        [round(fmean(x * y for x, y in zip(a, b, strict=True)), 12) for b in columns]
        for a in columns
    ]


def molecular(folder):
    source = (folder / "crypt.xlsx").read_bytes()
    if digest(source) != build_v2_crypt.SHA256:
        raise ValueError("Robinson input changed")
    rows = list(build_v2_crypt._rows(source))
    build_v2_crypt._aggregate(rows)
    groups = (defaultdict(list), defaultdict(list))
    for row in rows:
        groups[int(row["F"].startswith("POLD1"))][row["C"]].append(
            tuple(math.log(float(row[k])) for k in "LNR")
        )
    return groups


def contrasts(vs):
    # Difference from the mean of the OTHER log readings in the same donor.
    means = list(map(fmean, zip(*vs, strict=True)))
    return [
        [(x - m) * len(vs) / (len(vs) - 1) for x, m in zip(v, means, strict=True)]
        for v in vs
    ]


def crypt_panel(group):
    clusters = [contrasts(v) for v in group.values()]
    matrices = [moment(v) for v in clusters]
    return {
        "donors": len(group),
        "crypts": sum(map(len, clusters)),
        "moment": [
            [round(fmean(m[i][j] for m in matrices), 12) for j in range(3)]
            for i in range(3)
        ],
    }, clusters


def build(folder):
    inputs = build_v3_physical.build(folder) | {
        "systems": blood(folder),
        "vitals": build_v3_vitals.build(folder),
    }
    packet = {"weights": engine.WEIGHTS, "panels": {}}
    target = {}
    clusters = {}
    for k, channels in CHANNELS.items():
        train, test = inputs[k]
        dev, _ = physical_vectors(train)
        hidden, sd = physical_vectors(test)
        packet["panels"][k] = {
            "channels": channels,
            "train": len(train),
            "test": len(test),
            "steps": len(next(iter(train.values()))) // 2,
            "moment": moment(dev),
        }
        target[k] = {"moment": moment(hidden), "scale": [round(x, 12) for x in sd]}
        clusters[k] = [[v] for v in hidden]
    train, test = molecular(folder)
    packet["crypt"], _ = crypt_panel(train)
    target["crypt"], clusters["crypt"] = crypt_panel(test)
    packet["crypt"].update(test_donors=len(test), test_crypts=target["crypt"]["crypts"])
    packet["packet_id"] = digest(serialized(packet))
    return packet, target, clusters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    packet, target, _ = build(args.folder)
    for name, item in [("packet", packet), ("moments", target)]:
        if serialized(item) != (ROOT / (name + ".json")).read_bytes():
            raise SystemExit(f"Mismatch in {name}")
    print("All development and held-out summaries match.")
